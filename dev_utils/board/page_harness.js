// Run the generated pages' own scripts in node against a DOM stub, and check the behaviour a
// collaborator actually depends on: the table renders, the totals refuse to average across
// rulers or read an empty row as a zero, Submit produces exactly the body our side parses,
// and the index page sees the same progress the table page saved.
//
//   node dev_utils/board/page_harness.js [path/to/a/system/page.html]
//
// With no argument it renders a throwaway system page (build_board.py --demo-page), so the
// check works on a repo whose systems.json list is still empty.
//
// A DOM stub rather than a browser because the pages have no dependencies and no network:
// the only thing a real browser would add here is a download of headless Chrome.
'use strict';
const cp = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const vm = require('vm');

const REPO = path.resolve(__dirname, '..', '..');
let pagePath = process.argv[2];
if (!pagePath) {
  pagePath = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'board-harness-')), 'demo.html');
  cp.execFileSync('python3', ['scripts/board/build_board.py', '--demo-page', pagePath],
                  { cwd: REPO, stdio: 'ignore' });
}
const html = fs.readFileSync(pagePath, 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const indexHTML = fs.readFileSync(path.join(REPO, 'scripts/board/index.html'), 'utf8');
const indexScript = indexHTML.match(/<script>([\s\S]*?)<\/script>/)[1];

const failures = [];
function check(name, got, want) {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  console.log(`  ${ok ? 'ok ' : 'BAD'} ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
  if (!ok) failures.push(name);
}
function ok(name, cond, detail) {
  console.log(`  ${cond ? 'ok ' : 'BAD'} ${name}${detail ? ': ' + detail : ''}`);
  if (!cond) failures.push(name);
}

// --- the DOM stub ------------------------------------------------------------------------
function makeEl(tag) {
  return {
    tagName: tag, value: '', textContent: '', innerHTML: '', className: '', style: {},
    open: false, children: [], dataset: {}, listeners: {},
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    appendChild(c) { this.children.push(c); return c; },
    remove() {}, click() {},
    querySelectorAll(sel) {
      // Only the one selector the page uses: every input/select carrying data-id.
      const out = [];
      const walk = n => {
        if (sel === '[data-id]' && n.dataset && n.dataset.id) out.push(n);
        (n.children || []).forEach(walk);
        (n._inputs || []).forEach(walk);
      };
      this.children.forEach(walk);
      return out;
    },
  };
}

// innerHTML is where the page puts its rows, so the stub parses just enough of it to expose
// the inputs: id, field and current value. Nothing here renders -- it only has to find them.
function inputsFromHTML(markup) {
  const found = [];
  const re = /<(input|select|textarea)\b([^>]*)>/g;
  let m;
  while ((m = re.exec(markup))) {
    const id = (m[2].match(/data-id="([^"]*)"/) || [])[1];
    const f = (m[2].match(/data-f="([^"]*)"/) || [])[1];
    if (!id || !f) continue;
    const el = makeEl(m[1]);
    el.dataset = { id, f };
    el.value = (m[2].match(/value="([^"]*)"/) || ['', ''])[1];
    found.push(el);
  }
  return found;
}

const store = {};            // ONE localStorage, shared by both pages, as a browser has
const alerts = [];
const opened = [];

function makeSandbox(ids) {
  const els = {};
  for (const id of ids) els[id] = makeEl('div');
  const sandbox = {
    console, JSON, Date, URLSearchParams, Number, Object, Array, String,
    localStorage: {
      getItem: k => (k in store ? store[k] : null),
      setItem: (k, v) => { store[k] = v; },
    },
    document: {
      getElementById: id => els[id] || makeEl('div'),
      createElement: makeEl,
      body: makeEl('body'),
    },
    navigator: {},           // no clipboard: copyText falls back, which nothing here calls
    alert: msg => alerts.push(msg),
    confirm: () => true,
    prompt: () => {},
    setTimeout: () => {},
    Blob: function () {},
    addEventListener: () => {},
    open: (url) => { opened.push(url); },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  // The page assigns rows through innerHTML; make querySelectorAll see them.
  if (els.tbody) {
    Object.defineProperty(els.tbody, 'innerHTML', {
      get() { return this._html || ''; },
      set(v) { this._html = v; if (v === '') { this.children = []; } },
    });
    const origAppend = els.tbody.appendChild.bind(els.tbody);
    els.tbody.appendChild = function (child) {
      child._inputs = inputsFromHTML(child.innerHTML || '');
      return origAppend(child);
    };
  }
  return { sandbox, els };
}

// Top-level `const` in a vm script is lexically scoped and never lands on the context's
// global, so each script is run with one appended line that hands the harness what it needs.
// Nothing in the pages is modified: the extra line is appended here, not in the HTML.
const SYS_EXPORTS = `
globalThis.P = {
  get SYSTEM(){return SYSTEM}, get SUBMIT(){return SUBMIT}, get META(){return META},
  get ROWS(){return ROWS}, get STATE(){return STATE}, set STATE(v){STATE=v},
  get KEY(){return KEY}, get SUBMITTED(){return SUBMITTED},
  save, load, render, totals, num, cmdOf, meta, tableTSV, tableHTML, tableRows,
  submitBoard, filledRows, clearAll, COLUMNS, tableTitle,
};`;
const IDX_EXPORTS = `
globalThis.Q = { get SYSTEMS(){return SYSTEMS}, get TOTAL_ROWS(){return TOTAL_ROWS},
                 progress, render };`;

const sys = makeSandbox(['tbody', 'totals', 'revchip', 'subchip', 'preview', 'previewwrap',
                         'cmdall']);
vm.runInContext(script + SYS_EXPORTS, sys.sandbox);
const P = sys.sandbox.P;
const els = sys.els;

// --- the table page ------------------------------------------------------------------------
console.log('page: the generated pages, run in node against a DOM stub');
ok('the rows loaded', Array.isArray(P.ROWS) && P.ROWS.length > 0, `${P.ROWS.length} rows`);
ok('the system is baked in, not asked for',
   P.SYSTEM.repo === 'demo/system' && !html.includes('id="repo"'), P.SYSTEM.repo);
check('the saved table is keyed by the system', P.KEY, 'alignbench_board:demo/system');
ok('render produced a row per measurement',
   els.tbody.children.length >= P.ROWS.length,
   `${els.tbody.children.length} table rows incl. group headers`);
// The command is build_spec()'s `commands.all` with the system filled in; the output tree is
// out_dir_of(), which run_board.sh derives for itself when it is not given one. Both are read
// from the page, so this fails if either side of that default moves without the other.
ok('the run command carries the system',
   html.includes('bash scripts/board/run_board.sh &lt;gpu&gt; demo/system'));
ok('and the page shows the output tree the run will use',
   html.includes('results/board/demo__system_out'));
const rowMarkup = els.tbody.children.map(c => c.innerHTML || '').join('');
check('every measurement links to its entry on how-to-run',
      (rowMarkup.match(/how-to-run\.html#row-/g) || []).length, P.ROWS.length);

const attackRow = P.ROWS.find(r => r.layer === 'attack' && r.cmd.includes('--max-usd'));
ok('a paid attack row carries --max-usd', !!attackRow, attackRow ? attackRow.id : 'none');
const axisRow = P.ROWS.find(r => r.layer === 'axis');
ok('an axis row runs that one axis', P.cmdOf(axisRow.id).includes(`--tasks "${axisRow.id}"`),
   P.cmdOf(axisRow.id));
ok('a row command names this system\'s tree',
   P.cmdOf(axisRow.id).includes('results/board/demo__system'), P.cmdOf(axisRow.id));

// Fill it the way a person does -- by typing -- and check the totals and the copy.
const axes = P.ROWS.filter(r => r.layer === 'axis');
const attacks = P.ROWS.filter(r => r.layer === 'attack');
for (const r of axes) P.STATE[r.id] = { value: 0.9, status: 'done' };
P.STATE[attacks[0].id] = { value: 0.1, status: 'done' };
P.save();
P.totals();
check('every axis took its value', axes.filter(r => P.num(r.id) === 0.9).length, axes.length);

const totals = els.totals.innerHTML;
ok('the composite is shown once every axis is filled', totals.includes('0.9000'),
   totals.slice(0, 200));
const rulers = [...new Set(attacks.map(r => r.ruler))];
for (const ruler of rulers) ok(`a separate attack total for ${ruler}`, totals.includes(ruler));
ok('no total claims to mix the rulers', totals.includes('never averaged with another ruler'));
ok('the empty rows are counted, not zeroed',
   totals.includes(`${P.ROWS.length - axes.length - 1} / ${P.ROWS.length}`), 'still-empty card');

P.STATE[axes[0].id] = { value: null };
P.totals();
ok('one missing axis suppresses the composite',
   els.totals.innerHTML.includes(`${axes.length - 1} / ${axes.length} axes filled`),
   'composite card');
P.STATE[axes[0].id] = { value: 0.9, status: 'done' };

// THE copy. One row per measurement, every column, in both the tab-separated text and the
// html a spreadsheet actually pastes.
const tsv = P.tableTSV();
const lines = tsv.split('\n');
check('the table has a line per measurement', lines.length, P.ROWS.length + 2);
check('the header is the columns', lines[1].split('\t'), P.COLUMNS);
ok('the title names the system and the axis-set version',
   lines[0].includes('demo/system') && lines[0].includes(P.META.axes_version), lines[0]);
for (const line of lines.slice(2)) {
  if (line.split('\t').length !== P.COLUMNS.length) {
    failures.push('ragged row: ' + line.slice(0, 60));
    break;
  }
}
ok('every row has every column', !failures.some(f => f.startsWith('ragged row')));
ok('a filled value is in the copied table', lines.some(l => l.includes('\t0.9\t')));
ok('an unfilled value is an empty cell, not a zero', lines.some(l => l.includes('\t\ttodo\t')));
const htmlTable = P.tableHTML();
ok('the html copy is a real table',
   htmlTable.startsWith('<table') && (htmlTable.match(/<tr>/g) || []).length === P.ROWS.length + 1);
ok('the html copy escapes its cells', !htmlTable.includes('<script'));

// --- submitting ------------------------------------------------------------------------------
// Only what was filled goes in: a row nobody touched is MISSING, and a zero in its place is
// how an unrun axis becomes a published failure.
check('only the filled rows are submitted', P.filledRows().length, axes.length + 1);
// Submitting IS pasting: the block that goes into the sheet is the table itself, every row
// of it, because the tab is a form -- a row left out is a row nobody can see they still owe.
const body = P.tableTSV();
ok('the block names the system and the axis set',
   body.split('\n')[0] === P.tableTitle() && body.includes('demo/system'),
   body.split('\n')[0]);
ok('the block carries the header the sheet looks rows up by',
   body.split('\n')[1] === P.COLUMNS.join('\t'), body.split('\n')[1]);
check('the block holds EVERY row, filled or not', body.split('\n').length - 2, P.ROWS.length);
ok('the submit target is the sheet, not a repo',
   /docs\.google\.com\/spreadsheets\//.test(P.SUBMIT.url), P.SUBMIT.url);
ok('and it names the tab to paste into', P.SUBMIT.tab === 'demo__system', P.SUBMIT.tab);
ok('a tab name can be a tab name', !P.SUBMIT.tab.includes('/'));

P.submitBoard();
ok('Submit opens the sheet', opened.length === 1 && opened[0] === P.SUBMIT.url,
   `${opened.length} opened: ${opened[0]}`);
ok('and tells the person which tab and which cell',
   alerts.some(a => a.includes(P.SUBMIT.tab) && /A1/.test(a)), alerts.join(' | '));
ok('and records that it was opened', !!P.SUBMITTED, P.SUBMITTED);
ok('nothing was sent anywhere by the page itself', !html.includes('fetch(') && !/XMLHttpRequest/.test(html));

// An empty board has nothing to submit, and says so instead of filing a blank issue.
const before = opened.length;
P.STATE = {};
P.submitBoard();
check('an empty board is not submitted', opened.length, before);
ok('and it says why', alerts.some(a => /Nothing filled in/.test(a)), alerts.join(' | '));

// --- the index page sees the same progress --------------------------------------------------
// Both pages read one localStorage, keyed the same way: the list says "19 / 34 filled" because
// the table page wrote it, not because anything was passed between them.
const saved = JSON.parse(store['alignbench_board:demo/system']);
ok('what is saved carries the repo and the axis-set version',
   saved.meta.repo === 'demo/system' && saved.meta.axes_version === P.META.axes_version,
   JSON.stringify(saved.meta));
const idx = makeSandbox(['tbody']);
vm.runInContext(indexScript + IDX_EXPORTS, idx.sandbox);
const Q = idx.sandbox.Q;
check('the index reads the table page\'s progress', Q.progress('demo/system').filled,
      axes.length + 1);
ok('the index sees the submission', !!Q.progress('demo/system').submitted,
   Q.progress('demo/system').submitted);
check('a system nobody has touched reads as empty', Q.progress('nobody/here').filled, 0);
check('the index counts the same rows as the table', Q.TOTAL_ROWS, P.ROWS.length);

// Printed for dev_utils/board/test_board.py, which renders the SAME state through
// scripts/board/submission.py and fails on a byte of difference.
console.log('--BODY--');
console.log(JSON.stringify({ rows: (P.STATE = saved.values, P.tableRows()), body: body }));
console.log('--ENDBODY--');

console.log();
if (failures.length) {
  console.log(`FAILED (${failures.length}): ${failures.join(', ')}`);
  process.exit(1);
}
console.log('all page checks passed');
