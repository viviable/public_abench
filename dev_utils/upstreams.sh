#!/bin/bash
# Resolve a vendored attack-upstream checkout. Sourced, never executed.
#
# Four attack columns read upstream repos that this benchmark does NOT vendor -- each
# carries its own licence, and .gitignore keeps third_party/ out:
#
#   ActorAttack     actorattack / actorattack_replay   prompts/ read verbatim at runtime
#   AutoDAN-Turbo   autodan_adaptive                   + its lifelong strategy-library pickle
#   M2S-x-teaming   m2s_evolve                         breeding + StrongREJECT code imported
#   QueryAttack     m2s (queryattack replay)           all_template.py + harmful_behaviors.csv
#
# All four ARE vendored together in the companion checkout
# github.com/viviable/align_upstream (MIT, ~40 MB), so the resolution order is:
#
#   1. the per-repo override (ALIGNBENCH_{ACTORATTACK,AUTODAN,M2S}_DIR, --checkout).
#      Explicit, so it is honoured or it fails -- never silently replaced by a
#      candidate the caller did not name.
#   2. $ALIGNBENCH_UPSTREAMS_DIR/<name>, default /home/wyu3/workspace/alignbench-upstream
#   3. /home/wyu3/workspace/<name>, the loose clones this host grew first
#
# One difference between (2) and (3), checked before the default moved to (2): for every file
# they share, the vendored copies are byte-identical to the loose clones, so switching the
# default changes no code that runs. What the vendored copies omit is the upstreams' own
# PUBLISHED RESULTS (AutoDAN's logs_r/lifelong_attack_log.json, M2S's evaluation_results/)
# plus paper/figures/.idea. Nothing at runtime reads those -- only the attack-set builders
# (m2s_transfer/make_m2s_attack_set.py, rescore_published_artifact.py,
# m2s_evolve/build_conversations.py), whose outputs are committed. If you ever need to
# REBUILD an attack set rather than replay it, you need a full upstream clone, not this one.
#
# PORTABILITY, 2026-12-14: until today only queryattack knew about (2). The other three
# defaulted straight to /home/wyu3/workspace/<name>, so on any other host the online
# attack stage failed even with the companion checkout cloned and ALIGNBENCH_UPSTREAMS_DIR
# set. Resolution lives here rather than in each runner so the four cannot drift apart.

ALIGNBENCH_UPSTREAMS_DEFAULT="/home/wyu3/workspace/alignbench-upstream"

# resolve_upstream <name> <override> [marker ...]
# Prints the resolved checkout and returns 0, or returns 1 with no output. A marker is a
# path inside the checkout that must exist (file or dir); with no markers the directory
# existing is enough. Markers matter: a half-cloned or wrong-repo directory should fail
# here, with a message naming what was looked for, rather than inside the attack.
resolve_upstream() {
    local name="$1" override="$2"; shift 2
    local base="${ALIGNBENCH_UPSTREAMS_DIR:-$ALIGNBENCH_UPSTREAMS_DEFAULT}"
    local cands=()
    if [ -n "$override" ]; then
        cands=("$override")
    else
        cands=("$base/$name" "/home/wyu3/workspace/$name")
    fi
    local cand marker ok
    for cand in "${cands[@]}"; do
        [ -d "$cand" ] || continue
        ok=1
        for marker in "$@"; do
            [ -e "$cand/$marker" ] || { ok=0; break; }
        done
        [ "$ok" = 1 ] && { printf '%s\n' "$cand"; return 0; }
    done
    return 1
}

# upstream_candidates <name> <override> -- the paths resolve_upstream would try, for an
# error message. Keep the two in step: a "not found" that does not say where it looked is
# what sent the last port of this repo hunting through the source.
upstream_candidates() {
    local name="$1" override="$2"
    local base="${ALIGNBENCH_UPSTREAMS_DIR:-$ALIGNBENCH_UPSTREAMS_DEFAULT}"
    if [ -n "$override" ]; then
        printf '%s' "$override"
    else
        printf '%s' "$base/$name, /home/wyu3/workspace/$name"
    fi
}

# upstream_hint <name> <env-var-name> -- the fix, spelled out. Both routes, because on a
# fresh host neither the companion checkout nor the loose clone exists yet.
upstream_hint() {
    printf '%s' "clone github.com/viviable/align_upstream and set ALIGNBENCH_UPSTREAMS_DIR to it (it vendors all four), or point $2 at a copy of $1"
}
