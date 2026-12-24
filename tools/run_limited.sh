#!/usr/bin/env bash
# Run a command under the machine-wide RadioSim CPU budget.
#
# Every local RadioSim run on a developer machine (tests, scripts, benchmarks,
# docs builds) goes through this wrapper, from every session and worktree, so
# that all of them together never use more than RADIOSIM_CPU_BUDGET cores
# (default 5).  A core is a slot: a directory created with mkdir, which is
# atomic, under one shared folder outside any worktree.
#
#   tools/run_limited.sh -- pixi run python -m pytest tests/unit/test_x.py
#   tools/run_limited.sh -k 2 -- pixi run python -m pytest -n 2 --dist worksteal tests/unit/test_cli
#
# -k N takes N slots (N <= budget) for a command that runs N processes, such
# as pytest -n N.  The wrapper waits until the slots are free, pins every
# numerical library to one thread per process, runs the command, and releases
# the slots when it exits, however it exits.  A slot whose owner process no
# longer exists is reclaimed.
#
# It does not apply on CI runners or on the homelab's Slurm nodes, where the
# scheduler owns the cores.
set -u

budget="${RADIOSIM_CPU_BUDGET:-5}"
slots_dir="${RADIOSIM_CPU_SLOTS_DIR:-$HOME/.cache/radiosim-cpu-slots}"
want=1

while [ $# -gt 0 ]; do
    case "$1" in
        -k) want="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "usage: $0 [-k N] -- command [args...]" >&2; exit 64 ;;
    esac
done
if [ $# -eq 0 ]; then
    echo "usage: $0 [-k N] -- command [args...]" >&2
    exit 64
fi
case "$want" in
    ''|*[!0-9]*) echo "$0: -k needs a positive integer, got '$want'" >&2; exit 64 ;;
esac
if [ "$want" -lt 1 ] || [ "$want" -gt "$budget" ]; then
    echo "$0: -k $want is outside 1..$budget (the budget is $budget cores for all sessions together)" >&2
    exit 64
fi

mkdir -p "$slots_dir"
held=()

release() {
    for s in "${held[@]:-}"; do
        [ -n "$s" ] && rm -rf "$s"
    done
    held=()
}
trap 'release' EXIT
trap 'release; exit 130' INT
trap 'release; exit 143' TERM

reclaim_stale() {
    local s owner
    for s in "$slots_dir"/slot-*; do
        [ -d "$s" ] || continue
        owner="$(cat "$s/pid" 2>/dev/null || true)"
        if [ -z "$owner" ]; then
            # A slot is created and its pid written in two steps; leave a very
            # new one alone and reclaim one that has stayed empty.
            if [ -n "$(find "$s" -maxdepth 0 -mmin +1 2>/dev/null)" ]; then
                rm -rf "$s"
            fi
        elif ! kill -0 "$owner" 2>/dev/null; then
            rm -rf "$s"
        fi
    done
}

try_take() {
    local i s
    for i in $(seq 1 "$budget"); do
        s="$slots_dir/slot-$i"
        if mkdir "$s" 2>/dev/null; then
            echo "$$" > "$s/pid"
            held+=("$s")
            [ "${#held[@]}" -ge "$want" ] && return 0
        fi
    done
    return 1
}

waited=0
while true; do
    reclaim_stale
    if try_take; then
        break
    fi
    # Not enough free slots: give back what was taken, so two waiters cannot
    # block each other, and try again.
    release
    if [ "$waited" -eq 0 ]; then
        echo "$0: waiting for $want of $budget RadioSim CPU slots ($slots_dir)" >&2
    fi
    waited=$((waited + 1))
    sleep $((5 + RANDOM % 6))
done

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RADIOSIM_CPU_SLOTS_HELD="$want"

"$@"
status=$?
release
exit "$status"
