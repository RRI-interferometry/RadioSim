#!/bin/bash
# Run every reference-simulator comparison once, as a Slurm job on compute04.
#
# Started by hand at a merge checkpoint, from the root of the checkout to test:
#
#     sbatch tests/crossvalidation/checkpoint.sbatch                # all of them
#     sbatch tests/crossvalidation/checkpoint.sbatch casa oskar     # some
#
# Each name is one locked pixi environment (`crossval` for pyuvsim, otherwise
# `crossval-<name>`) and its task in pixi.toml; a missing environment is
# installed, and OSKAR is built, so the first run in a checkout takes longer.
#
# Results go to $CROSSVAL_RESULTS, default `output/crossval-checkpoint/<commit>-<job>`
# in the checkout (git ignores `output/`): for each simulator `<name>.json` (the
# result), `.xml`, `.log`, `.meta` and `.packages.txt`, and one `summary.md` to
# paste into the checkpoint log. The summary is rewritten after each simulator,
# so a job that hits its time limit still leaves one; names not reached read "no
# result". One simulator failing does not stop the others. The job's exit status
# is 0 only if all of them passed.
#
# Inputs (environment variables, all optional):
#   CROSSVAL_RESULTS   the result directory; must be new or empty.
#   CROSSVAL_SCRATCH   parent of pytest's temporary directory. Default: the
#                      result directory. Not /tmp, which is RAM on compute04.
#   CROSSVAL_NODE_ENV  a file to source first (pixi on PATH, its cache).
#   OSKAR_SRC          an OSKAR checkout at the pinned commit (build_oskar.sh).
#SBATCH --job-name=radiosim-crossval
#SBATCH --partition=cpu
#SBATCH --nodelist=compute04
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/agents/radiosim/logs/%x-%j.log
set -uo pipefail

ALL=(pyuvsim matvis fftvis africanus ehtim herasim oskar casa)
NAMES=("$@")
[[ ${#NAMES[@]} -gt 0 ]] || NAMES=("${ALL[@]}")
for name in "${NAMES[@]}"; do
    if [[ " ${ALL[*]} " != *" $name "* ]]; then
        echo "unknown simulator '$name'; known: ${ALL[*]}" >&2
        exit 2
    fi
done

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 2
if [[ ! -f pixi.toml || ! -f tests/crossvalidation/summarize_results.py ]]; then
    echo "$PWD is not a RadioSim checkout; submit from its root" >&2
    exit 2
fi
NODE_ENV=${CROSSVAL_NODE_ENV:-/mnt/agents/radiosim/env.sh}
if [[ -f "$NODE_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$NODE_ENV"
fi
command -v pixi > /dev/null || { echo "pixi is not on PATH" >&2; exit 2; }
NODE_OSKAR=/mnt/agents/radiosim/crossenv-oskar/src
if [[ -z "${OSKAR_SRC:-}" && -d "$NODE_OSKAR" ]]; then
    export OSKAR_SRC=$NODE_OSKAR
fi

COMMIT=$(git rev-parse HEAD) || exit 2
JOB=${SLURM_JOB_ID:-local$$}
RESULTS=${CROSSVAL_RESULTS:-$PWD/output/crossval-checkpoint/${COMMIT:0:9}-$JOB}
mkdir -p "$RESULTS" || exit 2
RESULTS=$(cd "$RESULTS" && pwd)
if [[ -n "$(ls -A "$RESULTS")" ]]; then
    echo "$RESULTS is not empty" >&2
    exit 2
fi
SCRATCH=${CROSSVAL_SCRATCH:-$RESULTS}/pytest-tmp-$JOB
trap 'rm -rf "$SCRATCH"' EXIT

export MPLBACKEND=Agg RADIOSIM_CROSSVAL_METRICS=1
export OSKAR_JOBS=${OSKAR_JOBS:-${SLURM_CPUS_PER_TASK:-4}}
STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
T0=$(date +%s)

# Rewrite summary.md; the status is the summariser's (0 = all passed).
summarize() {
    local table rc now
    table=$(pixi run --frozen -e crossval python -I \
        tests/crossvalidation/summarize_results.py "$RESULTS" "${NAMES[@]}")
    rc=$?
    now=$(git rev-parse HEAD)
    {
        echo "Cross-validation checkpoint, commit \`$COMMIT\`, job $JOB on $(uname -n)"
        echo "($(uname -sm)), started $STARTED, $(($(date +%s) - T0)) s."
        if [[ "$now" != "$COMMIT" || -n "$(git status --porcelain)" ]]; then
            echo
            echo "**The checkout was modified or moved (now \`$now\`): not a result for that commit.**"
        fi
        echo
        echo "$table"
    } > "$RESULTS/summary.md"
    return "$rc"
}

# install NAME ENV: the locked environment and, for OSKAR, its build.
install() {
    pixi install --locked -e "$2" || return
    [[ "$1" != oskar ]] || pixi run --frozen -e "$2" crossval-oskar-build
}

# The packages that identify each reference in `pixi list`.
reference() {
    case "$1" in
        africanus) package=codex-africanus ;;
        herasim) package=hera-sim ;;
        casa) package=casatools ;;
        oskar)
            awk '/^OSKAR commit:/ { print "OSKAR " substr($3, 1, 7) }' \
                "${OSKAR_ROOT:-.pixi/crossval-build/oskar}/BUILD-INFO.txt"
            return
            ;;
        *) package=$1 ;;
    esac
    awk -v p="$package" '{ n = tolower($1); gsub("_", "-", n) } n == p { print p " " $2 }' \
        "$RESULTS/$1.packages.txt"
}

# The summariser runs in `crossval`, so that environment is needed in any case.
pixi install --locked -e crossval || exit 1

for name in "${NAMES[@]}"; do
    task=crossval-$name
    [[ "$name" != pyuvsim ]] || task=crossval
    echo "=== $name ($(date -Is))"
    if ! install "$name" "$task" > "$RESULTS/$name.log" 2>&1; then
        echo "error=installing or building $task failed, see $name.log" > "$RESULTS/$name.meta"
        tail -n 20 "$RESULTS/$name.log"
        summarize
        continue
    fi
    pixi list --frozen -e "$task" > "$RESULTS/$name.packages.txt" 2> /dev/null
    start=$(date +%s)
    pixi run --frozen -e "$task" "$task" -- -rfEsx \
        --basetemp="$SCRATCH" -o junit_logging=system-out \
        --junitxml="$RESULTS/$name.xml" >> "$RESULTS/$name.log" 2>&1
    rc=$?
    {
        echo "exit=$rc"
        echo "wall_s=$(($(date +%s) - start))"
        echo "reference=$(reference "$name")"
    } > "$RESULTS/$name.meta"
    tail -n 1 "$RESULTS/$name.log"
    summarize
done

summarize
rc=$?
echo
cat "$RESULTS/summary.md"
echo
echo "results: $RESULTS"
echo "exit $rc wall $(($(date +%s) - T0)) s end $(date -Is)"
exit "$rc"
