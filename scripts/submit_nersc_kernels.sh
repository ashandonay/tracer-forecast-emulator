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
#   ./scripts/submit_nersc_kernels.sh                 # all 30
#   ./scripts/submit_nersc_kernels.sh --array=2       # one task, e.g. a smoke test
#   ./scripts/submit_nersc_kernels.sh --time=08:00:00 --array=24-29   # QSO, longer
#
# Any extra arguments are forwarded to sbatch, so --array/--time/--qos overrides
# work as usual. LOGDIR overrides where logs land.

set -euo pipefail

if [[ -z "${SCRATCH:-}" ]]; then
    echo "SCRATCH is not set -- are you on NERSC?" >&2
    exit 1
fi

LOGDIR="${LOGDIR:-$SCRATCH/bedcosmo/num_tracers/emulator/shapefit/logs}"
mkdir -p "$LOGDIR"

echo "logs    -> $LOGDIR/thecov_kernels_%A_%a.out"
echo "kernels -> ${OUTDIR:-$SCRATCH/bedcosmo/num_tracers/emulator/shapefit/thecov_kernels}"

exec sbatch \
    --output="$LOGDIR/thecov_kernels_%A_%a.out" \
    "$@" \
    scripts/nersc_thecov_kernels.sh
