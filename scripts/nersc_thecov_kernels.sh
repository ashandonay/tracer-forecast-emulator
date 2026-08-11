#!/bin/bash
#SBATCH --account=desi
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=05:00:00
#SBATCH --job-name=thecov_kernels
#SBATCH --output=logs/thecov_kernels_%A_%a.out
#SBATCH --array=0-29
#
# thecov survey-window kernels, one SLURM array task per (tracer, N_tracers).
#
# --array submits each task as a SEPARATELY SCHEDULED job with its own node, so
# the grid runs as wide as the queue allows rather than serially. 30 tasks at
# ~2h each is ~2h wall clock if they start together, against ~60h on a single
# 64-core box.
#
# Set --array to match `make_nersc_joblist.py`'s reported range: it prints it.
# The default 0-29 is the 6x6 grid minus LRG2, which was done locally.
#
# BEFORE FIRST RUN
#   1. Generate the job list locally and copy it here with the repo:
#        python scripts/make_nersc_joblist.py
#   2. Point LSS_DIR at the DR1 clustering catalogues on CFS. THIS PATH IS NOT
#      VERIFIED -- confirm it before submitting, and note the files needed are
#      {parent}_{NGC,SGC}_{0,1}_clustering.ran.fits plus the matching .dat.fits.
#   3. thecov is NOT part of the DESI stack. Install it into a writable env:
#        # Environment. The remote entry point imports NO desilike and NO torch, so it
# does not need the emulator env -- only numpy, fitsio, mockfactory, pypower,
# cosmoprimo and thecov. The DESI stack has all but thecov, which is why it is
# the default. Override if you would rather use the emulator env that the rest
# of the NERSC work uses:
#     THECOV_ENV=conda sbatch scripts/nersc_thecov_kernels.sh
# Check what a candidate env actually has before committing 30 jobs:
#     python -c "import numpy,fitsio,mockfactory,pypower,cosmoprimo,thecov" \
#         && echo ALL PRESENT
case "${THECOV_ENV:-desi}" in
  desi)  source /global/common/software/desi/desi_environment.sh main ;;
  conda) source "$(conda info --base)/etc/profile.d/conda.sh"
         conda activate "${THECOV_CONDA_ENV:-$HOME/.conda/envs/emulator}" ;;
  none)  echo "THECOV_ENV=none: using the ambient environment" ;;
  *)     echo "unknown THECOV_ENV=$THECOV_ENV (desi|conda|none)" >&2; exit 1 ;;
esac

python -c "import numpy, fitsio, mockfactory, pypower, cosmoprimo, thecov" || {
    echo "missing dependencies in this environment -- see the header" >&2
    exit 1
}
#        pip install --user thecov
#      (mockfactory, pypower, fitsio and cosmoprimo come with the DESI env.)
#
# AFTERWARDS
#   Kernels are ~90 MB each; 30 of them is ~2.7 GB. NERSC blocks OUTBOUND ssh,
#   so PULL them from entropy rather than pushing, and note MFA needs a real
#   terminal (see `project_shapefit_bundle_blocker`).
#
# Submit:
#   sbatch scripts/nersc_thecov_kernels.sh
# Fewer jobs (e.g. one N per tracer):
#   python scripts/make_nersc_joblist.py --n-factors 1.0
#   sbatch --array=0-4 scripts/nersc_thecov_kernels.sh

set -euo pipefail

JOBLIST="${JOBLIST:-scripts/nersc_joblist.tsv}"
LSS_DIR="${LSS_DIR:-/global/cfs/cdirs/desi/survey/catalogs/DR1/LSS/iron/LSScats/v1.5}"
OUTDIR="${OUTDIR:-$SCRATCH/thecov_cache/kernels}"
KMODES="${KMODES:-5000}"

# One node per task, so give thecov the whole node. The generation ops note a
# 128-worker ceiling (256 stalls), and 128 is exactly --cpus-per-task here.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-128}"

# Environment. The remote entry point imports NO desilike and NO torch, so it
# does not need the emulator env -- only numpy, fitsio, mockfactory, pypower,
# cosmoprimo and thecov. The DESI stack has all but thecov, which is why it is
# the default. Override if you would rather use the emulator env that the rest
# of the NERSC work uses:
#     THECOV_ENV=conda sbatch scripts/nersc_thecov_kernels.sh
# Check what a candidate env actually has before committing 30 jobs:
#     python -c "import numpy,fitsio,mockfactory,pypower,cosmoprimo,thecov" \
#         && echo ALL PRESENT
case "${THECOV_ENV:-desi}" in
  desi)  source /global/common/software/desi/desi_environment.sh main ;;
  conda) source "$(conda info --base)/etc/profile.d/conda.sh"
         conda activate "${THECOV_CONDA_ENV:-$HOME/.conda/envs/emulator}" ;;
  none)  echo "THECOV_ENV=none: using the ambient environment" ;;
  *)     echo "unknown THECOV_ENV=$THECOV_ENV (desi|conda|none)" >&2; exit 1 ;;
esac

python -c "import numpy, fitsio, mockfactory, pypower, cosmoprimo, thecov" || {
    echo "missing dependencies in this environment -- see the header" >&2
    exit 1
}

mkdir -p "$OUTDIR" logs

# Skip the header, take the row for this array index.
ROW=$(grep -v '^#' "$JOBLIST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [[ -z "$ROW" ]]; then
    echo "no job at index $SLURM_ARRAY_TASK_ID in $JOBLIST" >&2
    exit 1
fi
read -r LABEL PARENT ZMIN ZMAX P0 NF <<< "$ROW"

OUT="$OUTDIR/kernels_${LABEL}_n${NF}.npz"
if [[ -s "$OUT" ]] && [[ $(stat -c %s "$OUT") -gt 1000000 ]]; then
    echo "$OUT already present and non-stub; nothing to do."
    exit 0
fi

echo "task $SLURM_ARRAY_TASK_ID: $LABEL parent=$PARENT z=($ZMIN,$ZMAX) P0=$P0 n=$NF"
srun -n 1 -c "${SLURM_CPUS_PER_TASK:-128}" python bao/thecov_kernels.py \
    --label "$LABEL" --parent "$PARENT" \
    --zmin "$ZMIN" --zmax "$ZMAX" --fkp-p0 "$P0" --n-factor "$NF" \
    --lss-dir "$LSS_DIR" --out "$OUT" \
    --kmodes "$KMODES" --nthreads "${SLURM_CPUS_PER_TASK:-128}"
