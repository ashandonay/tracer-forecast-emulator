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
#   2. LSS_DIR defaults to the DR1 public catalogues on CFS (CHANGELOG S50).
#      Override only if that moves. Files used per tracer are
#      {parent}_{NGC,SGC}_{0,1}_clustering.ran.fits plus the matching .dat.fits.
#   3. No installs needed: the cosmodesi environment (the default below)
#      already carries all six imports INCLUDING thecov. Verified on
#      login14, 2026-08-11.
#
# AFTERWARDS
#   Kernels are ~90 MB each; 30 of them is ~2.7 GB. NERSC blocks OUTBOUND ssh,
#   so PULL them from entropy rather than pushing, and note MFA needs a real
#   terminal (see `project_shapefit_bundle_blocker`).
#
# Submit via the wrapper, which puts logs in $SCRATCH next to the kernels and
# creates the directory first -- SLURM opens --output at SUBMIT time, and the
# mkdir inside this script runs far too late:
#   ./scripts/submit_nersc_kernels.sh
#   ./scripts/submit_nersc_kernels.sh --array=2      # single task
#
# Submitting this script directly still works but falls back to the relative
# `logs/` below, which must already exist.
#
# Watch:      squeue -u $USER
# Post-mortem: sacct -X --format=JobID,State,Elapsed,MaxRSS,ExitCode -j <jobid>
# Outputs:    $SCRATCH/bedcosmo/num_tracers/emulator/shapefit/thecov_kernels/kernels_<TRACER>_n<N>.npz
#             NB $SCRATCH is PURGED on a rolling window -- pull these back
#             rather than leaving them there.
# Fewer jobs (e.g. one N per tracer):
#   python scripts/make_nersc_joblist.py --n-factors 1.0
#   sbatch --array=0-4 scripts/nersc_thecov_kernels.sh

set -euo pipefail

JOBLIST="${JOBLIST:-scripts/nersc_joblist.tsv}"
# The DR1 public LSS catalogues, the path CHANGELOG S50 established by reading
# them directly on CFS (galaxy counts matched N_dr1 exactly). Note `public/dr1`
# and the LOWERCASE `dr1` in the catalogs path -- an earlier guess of
# `survey/catalogs/DR1/...` does not exist.
LSS_DIR="${LSS_DIR:-/global/cfs/cdirs/desi/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5}"
# Mirrors what util.logs_dir/plots_dir build locally:
# $SCRATCH/bedcosmo/num_tracers/emulator/<analysis>/<kind>. These are shapefit
# work (CHANGELOG S94-S107) even though the entry point lives in bao/ next to
# the covariance engine it validates. The script mkdir -p's this, so nothing
# needs creating by hand.
# ANALYSIS picks the output tree. This is load-bearing, not cosmetic: the
# filename below encodes kmin but NOT kmax, so a BAO-grid run (kmax=0.30)
# left on the shapefit default would land on
# kernels_<T>_n1.0_kmin0.01.npz -- the SAME path as shapefit's validated
# kmax=0.20 production kernels -- and the staleness guard below, finding a grid
# mismatch, would RECOMPUTE over them. Set ANALYSIS=bao for BAO grids.
ANALYSIS="${ANALYSIS:-shapefit}"
case "$ANALYSIS" in
    shapefit|bao) ;;
    *) echo "ERROR: ANALYSIS must be 'shapefit' or 'bao' (got '$ANALYSIS')" >&2
       exit 2 ;;
esac
OUTDIR="${OUTDIR:-$SCRATCH/bedcosmo/num_tracers/emulator/$ANALYSIS/thecov_kernels}"
KMODES="${KMODES:-5000}"
# Kernel k-grid. KMIN sits a bin below FIT_KMIN on purpose: thecov miscounts
# Nmodes in the first bin of its enumeration, so building on the fit's own
# kmin corrupts a bin that is INSIDE the fit range (CHANGELOG S110).
KMIN="${KMIN:-0.01}"
KMAX="${KMAX:-0.2}"
DK="${DK:-0.005}"
FIT_KMIN="${FIT_KMIN:-0.02}"

# Refuse the combination that silently destroys the shapefit set.
if [[ "$OUTDIR" == *"/shapefit/thecov_kernels" && "$KMAX" != "0.2" ]]; then
    echo "ERROR: KMAX=$KMAX writing into the shapefit kernel tree would overwrite" >&2
    echo "       its kmax=0.2 production kernels (the filename carries no kmax)." >&2
    echo "       Set ANALYSIS=bao, or OUTDIR explicitly." >&2
    exit 2
fi


# One node per task, so give thecov the whole node. The generation ops note a
# 128-worker ceiling (256 stalls), and 128 is exactly --cpus-per-task here.
#
# The parallelism is a FORKED PROCESS POOL -- SurveyGeometry(nthreads=N) builds
# a multiprocessing pool, and each child inherits this process's environment.
# So OMP_NUM_THREADS must be 1, not N: setting it to 128 alongside 128 workers
# entitles every child to a full 128-thread BLAS pool and oversubscribes the
# node ~128x. That is the likely reason the first round of ELG2/LRG3/QSO jobs
# hit the 5h wall while LRG2 finished in 2h16m LOCALLY on half the cores.
# The worker count is passed separately via --nthreads below.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Environment. The remote entry point imports NO desilike and NO torch, so it
# does not need the emulator env -- only numpy, fitsio, mockfactory, pypower,
# cosmoprimo and thecov. The DESI stack has all but thecov, which is why it is
# the default. Measured on login14 (2026-08-11):
#   cosmodesi  all six present, nothing to install          <- default
#   desi       numpy, fitsio only
#   conda      ~/.conda/envs/emulator: numpy, cosmoprimo only
# Override with:
#     THECOV_ENV=desi|conda|none sbatch scripts/nersc_thecov_kernels.sh
# Check what a candidate env actually has before committing 30 jobs:
#     python -c "import numpy,fitsio,mockfactory,pypower,cosmoprimo,thecov" \
#         && echo ALL PRESENT
# `set -u` is fatal here: these are third-party environment scripts and they
# reference variables that are unset in a clean batch environment -- cosmodesi's
# line 11 uses DESI_ROOT, which a login shell happens to have and a batch job
# does not. `set -e` is disabled for the same reason (module systems return
# non-zero on benign paths). Both are restored immediately after.
set +eu
case "${THECOV_ENV:-cosmodesi}" in
  cosmodesi)
         # The clustering/cosmology stack -- pypower, mockfactory, cosmoprimo,
         # AND thecov, all present with no installs. This is the one that works.
         source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main ;;
  desi)  # The base DESI stack has numpy and fitsio but NOT mockfactory,
         # pypower or cosmoprimo. Kept for reference; it will fail preflight.
         source /global/common/software/desi/desi_environment.sh main ;;
  conda) source "$(conda info --base)/etc/profile.d/conda.sh"
         conda activate "${THECOV_CONDA_ENV:-$HOME/.conda/envs/emulator}" ;;
  none)  echo "THECOV_ENV=none: using the ambient environment" ;;
  *)     echo "unknown THECOV_ENV=$THECOV_ENV (desi|conda|none)" >&2; exit 1 ;;
esac
set -eu

# CPU nodes have no GPU, and nothing on this path uses jax or cupy. Without
# this, jax's CUDA plugin probe prints a full RuntimeError traceback that reads
# as a crash while the job is running perfectly.
#
# This MUST come after the environment sourcing above: cosmodesi_environment.sh
# sets its own JAX_PLATFORMS, so exporting before it is silently overwritten --
# which is why the traceback kept appearing despite this being set.
export JAX_PLATFORMS=cpu

# Report EVERY missing module, not just the first. A one-at-a-time preflight
# turns a wrong-env diagnosis into several round trips, and on NERSC each one
# costs a login hop.
python - <<'PYCHECK' || exit 1
import importlib, sys
need = ["numpy", "fitsio", "mockfactory", "pypower", "cosmoprimo", "thecov"]
missing = []
for m in need:
    try:
        importlib.import_module(m)
        print(f"  OK   {m}")
    except Exception as exc:
        missing.append(m)
        print(f"  MISS {m}  ({type(exc).__name__})")
if missing:
    print("\nmissing: " + " ".join(missing), file=sys.stderr)
    print("THECOV_ENV=cosmodesi (the default) has all six with no installs",
          file=sys.stderr)
    sys.exit(1)
PYCHECK

mkdir -p "$OUTDIR" logs

# Skip the header, take the row for this array index.
ROW=$(grep -v '^#' "$JOBLIST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
if [[ -z "$ROW" ]]; then
    echo "no job at index $SLURM_ARRAY_TASK_ID in $JOBLIST" >&2
    exit 1
fi
# OM is a 7th, OPTIONAL column (S145). Six-column joblists leave it empty and
# behave exactly as before; without naming it here `read` would fold a 7th field
# into NF, silently mislabelling the output and building at the wrong density.
read -r LABEL PARENT ZMIN ZMAX P0 NF OM <<< "$ROW"

# The GRID goes in the filename. Without it, a re-run on a corrected kmin
# points set_resume_file at the OLD file, whose load "might override your
# settings" (thecov's own warning) -- it restores kmin/kbins from the
# pickle, finds every row complete, skips them all and rewrites the same
# wrong file. The job then "succeeds" having done nothing, and the guard
# flags it again on the next run, forever.
# kmax is in the name so a BAO grid cannot land on a shapefit kernel; see
# util.thecov_kernel_path, which resolves the same convention.
# Off-fiducial kernels carry Omega_m in the name and must NEVER collide with a
# fiducial file: the whole point of building them is to score the frozen
# fiducial kernels against them, and a collision would compare a file to itself.
# Matches util.thecov_kernel_path's convention.
if [[ -n "$OM" ]]; then
    OMTAG=$(printf "_om%.4f" "$OM")
    OMARG=(--omega-m "$OM")
else
    OMTAG=""
    OMARG=()
fi
OUT="$OUTDIR/kernels_${LABEL}_n${NF}_kmin${KMIN}_kmax${KMAX}${OMTAG}.npz"
# Skip only if the kernels are COMPLETE. Size is not enough: set_resume_file
# writes a 387-byte stub at startup, and a job killed midway leaves a partial
# checkpoint that is comfortably over any size threshold. Resuming is the whole
# point of --resume-file, so a check that cannot tell partial from finished
# would silently carry truncated kernels into the covariance.
if [[ -s "$OUT" ]] && python - "$OUT" "$KMODES" "$KMIN" "$KMAX" "$DK" <<'PYDONE'
import pickle, sys
import numpy as np
try:
    g = pickle.load(open(sys.argv[1], "rb"))
    W = g.WinKernel
except Exception:
    sys.exit(1)                       # stub or unreadable -> recompute
# thecov initialises WinKernel to NaN and fills it one k-bin row at a time,
# skipping rows where WinKernel[i,0,0,0] is not NaN on resume. So NaN is the
# "not computed yet" sentinel and a complete file has none. An earlier version
# of this check tested for all-zero rows instead, which was the wrong sentinel
# -- harmless, since isfinite caught it, but it could have rejected a complete
# file whose boundary row happened to be entirely zeroed.
done = np.isfinite(W[:, 0, 0, 0]).all()
# Also require the SAMPLING to match. A smoke run at --kmodes 25 produces a
# file that is complete by every other measure -- finite, no NaN rows -- and
# would be skipped as production work. S106 measured that even 1500 kmodes
# returns a non-positive-definite matrix, so under-sampled kernels are not a
# degraded result but a wrong one, and nothing downstream would notice.
want = int(sys.argv[2])
got = int(getattr(g, "kmodes_sampled", -1))
if got != want:
    print(f"  {sys.argv[1]}: kmodes_sampled={got}, want {want} -- recomputing",
          file=sys.stderr)
    sys.exit(1)
# And the GRID. thecov's sample_kmodes miscounts Nmodes in the first bin of its
# enumeration (1.607x high for LRG1 at kmin=0.02, against an analytic count that
# every other bin reproduces to <=0.6%), so kernels built with the fit's own
# kmin are wrong in that bin -- ~1.9x low in the covariance, 12% in sigma(m) --
# while passing every check above. Nothing downstream can detect it, so a cached
# file on the wrong grid must be recomputed, not reused.
kmin, kmax, dk = (getattr(g, a, None) for a in ("kmin", "kmax", "dk"))
w_kmin, w_kmax, w_dk = (float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
if kmin is None or any(abs(a - b) > 1e-12
                       for a, b in ((kmin, w_kmin), (kmax, w_kmax), (dk, w_dk))):
    print(f"  {sys.argv[1]}: grid (kmin,kmax,dk)=({kmin},{kmax},{dk}), "
          f"want ({w_kmin},{w_kmax},{w_dk}) -- recomputing", file=sys.stderr)
    sys.exit(1)
sys.exit(0 if done and np.isfinite(W).all() else 1)
PYDONE
then
    echo "$OUT has complete kernels; nothing to do."
    exit 0
fi

echo "task $SLURM_ARRAY_TASK_ID: $LABEL parent=$PARENT z=($ZMIN,$ZMAX) P0=$P0 n=$NF"
srun -n 1 -c "${SLURM_CPUS_PER_TASK:-128}" python src/tracer_forecast_emulator/bao/thecov_kernels.py \
    --label "$LABEL" --parent "$PARENT" \
    --zmin "$ZMIN" --zmax "$ZMAX" --fkp-p0 "$P0" --n-factor "$NF" \
    --lss-dir "$LSS_DIR" --out "$OUT" \
    --kmodes "$KMODES" --nthreads "${SLURM_CPUS_PER_TASK:-128}" \
    --kmin "$KMIN" --kmax "$KMAX" --dk "$DK" --fit-kmin "$FIT_KMIN" \
    "${OMARG[@]}"
