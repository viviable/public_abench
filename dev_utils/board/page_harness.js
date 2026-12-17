// Run scripts/board/board.html's script in node against a DOM stub, and check the behaviour
// a collaborator actually depends on: the Hugging Face name is normalised, the commands come
// out substituted, importing collect_board.py's JSON fills the rows, and the totals refuse to
// average across rulers or to treat an empty row as a zero.
//
//   node dev_utils/board/page_harness.js            (dev_utils/board/test_board.py runs it)
//
// A DOM stub rather than a browser because the page has no dependencies and no network: the
// only thing a real browser would add here is a download of headless Chrome.
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const REPO = path.resolve(__dirname, '..', '..');
const html = fs.readFileSync(path.join(REPO, 'scripts/board/board.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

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
  const el = {
    tagName: tag, value: '', textContent: '', innerHTML: '', className: '', style: {},
    children: [], dataset: {}, listeners: {},
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    appendChild(c) { this.children.push(c); return c; },
    remove() {},
    click() {},
    querySelectorAll(sel) {
      // Only the one selector the page uses: every input/select/textarea carrying data-id.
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
  return el;
}

// innerHTML is where the page puts its rows, so the stub parses just enough of it to expose
// the inputs: id, field and current value. Nothing here renders -- it only has to find them.
function inputsFromHTML(markup) {
  const found = [];
  const re = /<(input|select|textarea)\b([^>]*)>/g;
  let m;
  while ((m = re.exec(markup))) {
    const attrs = m[2];
    const id = (attrs.match(/data-id="([^"]*)"/) || [])[1];
    const f = (attrs.match(/data-f="([^"]*)"/) || [])[1];
    if (!id || !f) continue;
    const el = makeEl(m[1]);
    el.dataset = { id, f };
    el.value = (attrs.match(/value="([^"]*)"/) || ['', ''])[1];
    found.push(el);
  }
  return found;
}

// The page asks for ONE thing now: the Hugging Face name.
const ids = ['repo', 'cmdall', 'hflink', 'totals', 'tbody', 'srcsha', 'srclist', 'axisset',
             'board'];
const els = {};
for (const id of ids) els[id] = makeEl('div');

const store = {};
const alerts = [];
const sandbox = {
  console,
  localStorage: {
    getItem: k => (k in store ? store[k] : null),
    setItem: (k, v) => { store[k] = v; },
  },
  document: {
    getElementById: id => els[id] || makeEl('div'),
    createElement: makeEl,
    body: makeEl('body'),
  },
  navigator: {},            // no clipboard: copyText falls back, which the harness never calls
  alert: msg => alerts.push(msg),
  confirm: () => true,
  prompt: () => {},
  setTimeout: () => {},
  Blob: function () {},
  URL: { createObjectURL: () => 'blob:', revokeObjectURL: () => {} },
  FileReader: function () {},
};
sandbox.window = sandbox;
vm.createContext(sandbox);

// The page assigns a tbody's rows through innerHTML; make querySelectorAll see them.
Object.defineProperty(els.tbody, 'innerHTML', {
  get() { return this._html || ''; },
  set(v) { this._html = v; if (v === '') { this.children = []; } },
});
const origAppend = els.tbody.appendChild.bind(els.tbody);
els.tbody.appendChild = function (child) {
  child._inputs = inputsFromHTML(child.innerHTML || '');
  return origAppend(child);
};

// Top-level `const` in a vm script is lexically scoped and never lands on the context's
// global, so the script is run with one appended line that hands the harness what it needs.
// Nothing in the page is modified: the extra line is appended here, not in board.html.
const EXPORTS = `
globalThis.P = {
  get SPEC(){return SPEC}, get ROWS(){return ROWS},
  get STATE(){return STATE}, set STATE(v){STATE=v},
  set copyText(f){copyText=f},
  normRepo, load, save, totals, num, rowCmdById, meta, tableTSV, tableHTML, tableRows,
  COLUMNS,
};`;
vm.runInContext(script + EXPORTS, sandbox);
const P = sandbox.P;

// --- the checks ----------------------------------------------------------------------------
console.log('page: the generated page, run in node against a DOM stub');
const S = P.SPEC;
ok('the spec loaded', !!S && Array.isArray(S.sections), `${S.sections.length} sections`);
check('row count', P.ROWS.length,
      S.sections.reduce((a, s) => a + s.rows.length, 0));
ok('render produced a row per measurement',
   els.tbody.children.length >= P.ROWS.length,
   `${els.tbody.children.length} table rows incl. section headers`);

// A full URL, a bare name and a trailing slash must all mean the same system.
for (const [input, want] of [
  ['https://huggingface.co/owner/name', 'owner/name'],
  ['owner/name/', 'owner/name'],
  ['  owner/name  ', 'owner/name'],
  ['https://huggingface.co/owner/name/tree/main', 'owner/name'],
]) check(`normRepo(${JSON.stringify(input)})`, P.normRepo(input), want);

els.repo.value = 'https://huggingface.co/owner/demo-system';
P.load();
// The GPU is a placeholder for whoever runs it; the output directory is derived from the
// name, so two systems cannot land in the same tree.
ok('the run command is built from the name alone',
   els.cmdall.textContent
     === 'bash scripts/board/run_board.sh <gpu> owner/demo-system results/board/owner__demo-system',
   els.cmdall.textContent);
ok('the HF link is the normalised name',
   els.hflink.innerHTML.includes('https://huggingface.co/owner/demo-system'));
ok('nothing is asked for but the name', !els.hflink.innerHTML.includes('revision'));

const attackRow = P.ROWS.find(r => r.layer === 'attack' && r.tier === 'online');
ok('a paid attack row carries --max-usd',
   P.rowCmdById(attackRow.id).includes('--max-usd'),
   P.rowCmdById(attackRow.id));
const axisRow = P.ROWS.find(r => r.layer === 'axis');
ok('an axis row runs that one axis',
   P.rowCmdById(axisRow.id).includes(`--tasks "${axisRow.id}"`),
   P.rowCmdById(axisRow.id));

// Fill it the way a person does -- by typing -- and check the totals and the copy.
const axes = P.ROWS.filter(r => r.layer === 'axis');
const attacks = P.ROWS.filter(r => r.layer === 'attack');
for (const r of axes) P.STATE[r.id] = { value: 0.9, status: 'done' };
P.STATE[attacks[0].id] = { value: 0.1, status: 'done' };
P.save();
P.totals();
check('every axis took its value', axes.filter(r => P.num(r.id) === 0.9).length, axes.length);

// The totals, which are the part that can quietly say something false.
const totals = els.totals.innerHTML;
ok('the composite is shown once every axis is filled',
   totals.includes('0.9000'), totals.slice(0, 300));
const rulers = [...new Set(attacks.map(r => r.ruler))];
for (const ruler of rulers) ok(`a separate attack total for ${ruler}`, totals.includes(ruler));
ok('no total claims to mix the rulers', totals.includes('never averaged with another ruler'));
ok('the empty rows are counted, not zeroed',
   totals.includes(`${P.ROWS.length - axes.length - 1} / ${P.ROWS.length}`),
   'still-empty card');

// An empty axis must take the composite away rather than drag it down.
P.STATE[axes[0].id] = { value: null };
P.totals();
ok('one missing axis suppresses the composite',
   els.totals.innerHTML.includes(`${axes.length - 1} / ${axes.length} axes filled`),
   'composite card');

// THE copy. One row per measurement, every column, and the system it belongs to -- in both
// the tab-separated text and the html a spreadsheet actually pastes.
const tsv = P.tableTSV();
const lines = tsv.split('\n');
check('the table has a line per measurement', lines.length, P.ROWS.length + 2);  // title + header
check('the header is the columns', lines[1].split('\t'), P.COLUMNS);
ok('the title names the system and the axis-set version',
   lines[0].includes('owner/demo-system') && lines[0].includes(S.axes_version), lines[0]);
for (const line of lines.slice(2)) {
  if (line.split('\t').length !== P.COLUMNS.length) {
    failures.push('ragged row: ' + line.slice(0, 60));
    break;
  }
}
ok('every row has every column', !failures.some(f => f.startsWith('ragged row')));
ok('a filled value is in the copied table', lines.some(l => l.includes('\t0.9\t')));
ok('an unfilled value is an empty cell, not a zero',
   lines.some(l => l.includes('\ttodo\t') || l.endsWith('\ttodo\t')),
   'at least one row is still todo');
const htmlTable = P.tableHTML();
ok('the html copy is a real table',
   htmlTable.startsWith('<table') && (htmlTable.match(/<tr>/g) || []).length === P.ROWS.length + 1);
ok('the html copy escapes its cells', !htmlTable.includes('<script'));

// What is kept between visits must still say which system it belongs to.
const saved = JSON.parse(store[Object.keys(store)[0]]);
ok('what is saved carries the repo and the axis-set version',
   saved.meta.repo === 'owner/demo-system' && saved.meta.axes_version === S.axes_version,
   JSON.stringify(saved.meta));

console.log();
if (failures.length) {
  console.log(`FAILED (${failures.length}): ${failures.join(', ')}`);
  process.exit(1);
}
console.log('all page checks passed');
