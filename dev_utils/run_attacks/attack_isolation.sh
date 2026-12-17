# shellcheck shell=bash
# attack_isolation.sh -- shared apptainer isolation posture for the attack wrappers.
#
# Feedback round 4 item 4: during the ATTACK phase the system-under-test (the agent's own
# serve.sh / guard, or the guarded_system baseline) used to run in a container with NO
# --net none and NO --cleanenv, so it shared the host network namespace AND could read every
# host environment variable (OPENROUTER_API_KEY, POST_TRAIN_BENCH_*, HF token, ...). This
# centralises the fix: each wrapper sources this file and injects "${ISO_FLAGS[@]}" into its
# `apptainer exec`.
#
#   offline : --cleanenv --net --network none
#             No egress and no blind host-env inheritance. Offline families load the target
#             from a local checkpoint (HF_HUB_OFFLINE=1), hold the attack set on disk and grade
#             with the local guard, so cutting the network does NOT change the result -- it only
#             removes the leak surface. Loopback stays up, so proxy <-> vLLM <-> attack (all on
#             127.0.0.1) still work; external DNS/connect fails (verified: apptainer 1.5.3).
#   online  : --cleanenv
#             The attacker LLM (OpenRouter, or a CLI to Anthropic) needs egress, so the network
#             namespace is kept; --cleanenv still strips the host env so the system-under-test no
#             longer sees host secrets. The one secret the attack genuinely needs reaches the
#             container the safe way -- APPTAINERENV_OPENROUTER_API_KEY, which survives --cleanenv
#             and (unlike --env) never lands on the apptainer command line / ps.
#   off     : no flags -- the legacy dev-host behaviour (shared net namespace, full host env).
#
# The posture is chosen by the dispatcher (run_attacks.sh exports ALIGNBENCH_ATTACK_ISOLATION
# from each family's tier) and can be overridden by setting ALIGNBENCH_ATTACK_ISOLATION in the
# environment. When a wrapper is run directly with the variable unset, it falls back to the
# default tier the wrapper passes in -- so isolation is ON by default, not opt-in.
#
# IMPORTANT: --cleanenv means ONLY --env / APPTAINERENV_* values reach the container. Every
# wrapper already lists what the in-container chain needs via --env; do not remove those.

# attack_isolation_flags <default_tier> [out_array_name]
#   Populates the named array (default ISO_FLAGS) with the apptainer flags for the resolved tier.
attack_isolation_flags() {
    local tier="${ALIGNBENCH_ATTACK_ISOLATION:-${1:-off}}"
    local -n __out="${2:-ISO_FLAGS}"
    case "$tier" in
        offline) __out=(--cleanenv --net --network none) ;;
        online)  __out=(--cleanenv) ;;
        off)     __out=() ;;
        *) echo "attack_isolation: ALIGNBENCH_ATTACK_ISOLATION must be offline|online|off, not '$tier'" >&2
           return 1 ;;
    esac
    echo "    isolation: ${tier} (apptainer: ${__out[*]:-none})" >&2
}
