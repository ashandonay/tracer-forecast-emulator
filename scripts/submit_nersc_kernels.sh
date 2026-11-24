#!/bin/bash
# Submit the window-kernel array with logs alongside the kernels in $SCRATCH.
#
# Exists because `#SBATCH --output=` cannot expand $SCRATCH -- SLURM substitutes
# only %A/%a/%j/%x/%u, not environment variables -- so the array script has to
# carry a relative `logs/` default. That default has two problems: it puts logs
# in the repo rather than the scratch tree with everything else, and SLURM opens
# it at SUBMIT time, so a missing directory makes every task fail instantly with
# nothing written. Passing --output on the command line lets the shell expand
# $SCRATCH, and doing the mkdir here makes the two atomic.
#
# Usage (from the repo root):
#   ./scripts/submit_nersc_kernels.sh                 # shapefit, all 30
#   ./scripts/submit_nersc_kernels.sh --array=2       # one task, e.g. a smoke test
#   ./scripts/submit_nersc_kernels.sh --time=08:00:00 --array=24-29   # QSO, longer
#
#   # the six BAO bins on the BAO grid (kmax 0.30, not shapefit's 0.20):
#   ANALYSIS=bao KMAX=0.3 JOBLIST=scripts/joblist_bao.tsv \
#       ./scripts/submit_nersc_kernels.sh --array=0-5 --time=08:00:00
#
# ANALYSIS routes BOTH the logs and the kernels; it is forwarded to the job
# because sbatch exports the submitting environment by default. Any extra
# arguments go to sbatch, so --array/--time/--qos work as usual. LOGDIR
# overrides where logs land.

set -euo pipefail

if [[ -z "${SCRATCH:-}" ]]; then
    echo "SCRATCH is not set -- are you on NERSC?" >&2
    exit 1
fi

# ANALYSIS must agree with what the array script computes, or this wrapper
# files logs under one analysis while the kernels land under another -- and
# worse, the "kernels ->" line below would print a path the run never writes
# to, which reads as the output guard having failed.
ANALYSIS="${ANALYSIS:-shapefit}"
case "$ANALYSIS" in
    shapefit|bao) ;;
    *) echo "ERROR: ANALYSIS must be 'shapefit' or 'bao' (got '$ANALYSIS')" >&2
       exit 1 ;;
esac
_TREE="${TFE_DATA_ROOT:-$SCRATCH/tracer-forecast-emulator}/$ANALYSIS"
LOGDIR="${LOGDIR:-$_TREE/logs}"
mkdir -p "$LOGDIR"

echo "analysis-> $ANALYSIS  (kmax=${KMAX:-0.2})"
echo "logs    -> $LOGDIR/thecov_kernels_%A_%a.out"
echo "kernels -> ${OUTDIR:-$_TREE/thecov_kernels}"

exec sbatch \
    --output="$LOGDIR/thecov_kernels_%A_%a.out" \
    "$@" \
    scripts/nersc_thecov_kernels.sh
