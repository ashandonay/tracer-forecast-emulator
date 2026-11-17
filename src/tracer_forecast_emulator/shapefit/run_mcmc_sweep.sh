#!/usr/bin/env bash
# Overnight MCMC sweep: every tracer bin, several seeds, all in parallel.
#
# mcmc.py cannot use a multiprocessing Pool -- make_log_prob returns a closure
# over the desilike likelihood, which is not picklable -- so parallelism has to
# be ACROSS PROCESSES. One process per (tracer, seed), each pinned to a single
# BLAS thread so 24 jobs on a 64-core box do not oversubscribe each other.
#
# Each job writes its own JSON; comparison_plots.py `_load_mcmc` globs and
# unions the seeds per tracer, so the sweep needs no merge step.
#
#   ./run_mcmc_sweep.sh                          # 6 tracers x 4 seeds
#   NITER=1000 SEEDS="1 2" ./run_mcmc_sweep.sh   # shorter
#   TRACERS="LRG2 QSO" ./run_mcmc_sweep.sh       # subset
#   COSMO=fiducial ./run_mcmc_sweep.sh           # reproduce S57/S63
#
# NITER is a CEILING, not a target (S72). Each chain stops when emcee's
# criterion is met -- niter > 50*tau AND the tau estimate has settled to 1% --
# so a job that exits early converged, and one that reaches NITER did not.
# Which is which is recorded per seed in the JSON (`converged`, `converged_at`).
# S63's fixed 2500 landed at 9-12 tau because tau's ESTIMATE grows with chain
# length: a Kaiser smoke run watched it go 6 -> 13 -> 19 -> 24 while niter/tau
# sat at 8-10 throughout. Picking a bigger fixed number repeats that mistake.
#
# Seed sweeps are not optional here: `feedback_mcmc_chain_noise_sparse_tracers`
# and the bao CHANGELOG both record that per-seed scatter is what bites, and
# that it is worst for the sparse tracers (QSO, BGS) -- exactly the ones a
# single-seed run would mislead us about.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Every Python this script starts imports tracer_forecast_emulator from THIS
# checkout, not whichever one the editable install points at.
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-$HOME/miniconda3/envs/emulator/bin/python}"
TRACERS="${TRACERS:-BGS LRG1 LRG2 LRG3 ELG2 QSO}"
SEEDS="${SEEDS:-42 43 44 45}"
NITER="${NITER:-20000}"      # ceiling; see the convergence note above
BURN="${BURN:-0.4}"
THEORY="${THEORY:-rept}"
COSMO="${COSMO:-dr1_map}"    # S70/S71: DESI's published ShapeFit-alone MAP

# S128a: which window convolves the DERIVATIVES. "ours" is the DEFAULT and
# pairs with WINDOWED_COV=1 below; "desi" goes alongside the bundle covariance;
# WINDOW=none reproduces every pre-S128a chain, whose covariance is windowed and
# whose theory is not -- inconsistent, 30.6%% vs 16.9%% against DESI on sigma.
WINDOW="${WINDOW:-ours}"
# S135: the thecov series needs BOTH. --window only convolves the derivatives;
# until S135 there was no way to ask for the windowed COVARIANCE at all, so
# every chain before it sampled desilike's unwindowed Gaussian+SSC.
#
# BOTH ON BY DEFAULT. Every sweep in logs/ was already run this way by hand --
# none has WINDOW=none -- so the defaults now say what the runs actually do.
# Set WINDOW=none WINDOWED_COV=0 for the old unwindowed pair.
WINDOWED_COV="${WINDOWED_COV:-1}"
# S140: solve the 6 LINEAR EFT nuisances analytically instead of sampling them.
# They enter the prediction linearly, so their posterior is exactly Gaussian and
# the marginalisation is EXACT -- and they are the near-degenerate block (column
# correlation 0.994, S134c) that emcee's stretch move cannot explore: the
# un-marginalised chains recover only 54-57% of the correct nuisance width, and
# 8-21% for b2p/bsp. Costs 15% per iteration, drops 6 of 13 dimensions.
MARG_LINEAR="${MARG_LINEAR:-0}"
# S148. Per-tracer covariance override, as `cov_<tracer>.npz` in this directory.
# DESI's configuration -- derivatives at dr1_map with the covariance held at the
# FIDUCIAL -- is now mcmc.py's DEFAULT (`--cov-at fiducial`), so a plain
#   COSMO=dr1_map WINDOW=ours MARG_LINEAR=1 ./run_mcmc_sweep.sh
# already runs it: mcmc.py builds C at the fiducial itself and substitutes it.
# COV_AT=cosmology restores the old behaviour, both halves moving together.
COV_AT="${COV_AT:-fiducial}"
# COV_DIR still works and WINS over COV_AT -- point it at a
# `dump_fiducial_cov.py --out-dir` tree to reuse dumped matrices instead of
# rebuilding one per job. Per tracer, because each job here is one
# (tracer, seed) and mcmc.py's --cov-file is a single path.
COV_DIR="${COV_DIR:-}"
# S147. EFT nuisance fiducials as a JSON string, e.g.
#   NUISANCE_FID='{"alpha0p": 44.6}' ./run_mcmc_sweep.sh
# The emulator's inputs do not determine these, so they sit at the desilike
# prior centre by default -- a forced convention worth -45% to +41% on
# sigma(qiso) at Fisher level. Running a chain elsewhere tests whether a sampled
# posterior is less expansion-point-fragile than the Fisher is.
NUISANCE_FID="${NUISANCE_FID:-}"
# emcee evaluates half the ensemble per step, so useful POOL caps at nwalkers/2
# = 16. With 24 jobs on a 64-core box, 1 worker each leaves 40 cores idle; 2
# each uses 48. Results are unchanged -- the pool only parallelises the map,
# the proposals are generated identically.
POOL="${POOL:-0}"
# DESI-bundle series: covariance AND window from the same bundle variant.
#   DESI_COV=1 WINDOW=desi BUNDLE=full ./run_mcmc_sweep.sh
DESI_COV="${DESI_COV:-0}"
BUNDLE="${BUNDLE:-full}"
# Outputs go in RUNDIR, not a shared LOGDIR path. Two sweeps running at once --
# e.g. the DESI-bundle and thecov series -- previously wrote IDENTICAL json and
# npz filenames and silently clobbered each other; the first pair of concurrent
# runs lost chains before this was caught. `_load_mcmc(run_dir=...)` reads this
# layout directly.
CONFIG="${CONFIG:-marg}"
COVARGS=""
[ "$DESI_COV" = "1" ] && COVARGS="--desi-cov --bundle $BUNDLE"
[ "$WINDOWED_COV" = "1" ] && COVARGS="$COVARGS --windowed-cov"
[ "$MARG_LINEAR" = "1" ] && COVARGS="$COVARGS --marg-linear"
[ "$POOL" -gt 1 ] 2>/dev/null && COVARGS="$COVARGS --pool $POOL"

LOGDIR="$("$PY" -c "from tracer_forecast_emulator.util import logs_dir; print(logs_dir('shapefit'))")"
RUNDIR="$LOGDIR/mcmc_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUNDIR"

# One thread per process. Without this every job spawns its own BLAS pool and
# 24 jobs fight over 64 cores, which is slower than running them sequentially.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       JAX_PLATFORMS=cpu MPLBACKEND=Agg

njobs=0
for t in $TRACERS; do
  for s in $SEEDS; do
    njobs=$((njobs + 1))
    ( cd "$HERE" && "$PY" mcmc.py \
        --tracers "$t" --seeds "$s" --theory "$THEORY" \
        --max-iterations "$NITER" --burnin-frac "$BURN" \
        --cosmology "$COSMO" --window "$WINDOW" $COVARGS \
        --cov-at "$COV_AT" \
        ${COV_DIR:+--cov-file "$COV_DIR/cov_${t}.npz"} \
        ${NUISANCE_FID:+--nuisance-fid "$NUISANCE_FID"} \
        --json "$RUNDIR/mcmc_${CONFIG}_${t}_seed${s}.json" \
        --save-chain "$RUNDIR/chain_${CONFIG}_${t}.npz" \
    ) > "$RUNDIR/${t}_seed${s}.log" 2>&1 &
  done
done

cat > "$RUNDIR/RUN.md" <<EOF
# ShapeFit MCMC sweep

started    $(date)
tracers    $TRACERS
window     $WINDOW
desi-cov   $DESI_COV (bundle $BUNDLE)
windowedC  $WINDOWED_COV
marglinear $MARG_LINEAR
cov-at     $COV_AT   (fiducial = DESI's configuration, the default)
covdir     ${COV_DIR:-(none, C built at the fiducial in-process)}
nuisance   ${NUISANCE_FID:-(prior centre)}
pool       $POOL
seeds      $SEEDS
iterations <=$NITER  (CEILING; stops early on convergence, burn-in $BURN)
theory     $THEORY
cosmology  $COSMO
jobs       $njobs, one process per (tracer, seed), 1 BLAS thread each
json       $RUNDIR/mcmc_${CONFIG}_<tracer>_seed<seed>.json
chains     $RUNDIR/chain_${CONFIG}_<tracer>.npz

Progress:  tail -f $RUNDIR/LRG2_seed42.log
Summary:   grep -h 'tau_max' $RUNDIR/*.log
Converged: grep -c CONVERGED $RUNDIR/*.log
Plot:      python comparison_plots.py sigma

Partial chains land at $LOGDIR/shapefit_mcmc_<tracer>_seed<seed>_partial.npz
every $((2 * (NITER / 40 > 50 ? NITER / 40 : 50))) iterations and are deleted once the seed finishes, so an
interrupted sweep is recoverable rather than lost.
EOF

echo "launched $njobs jobs -> $RUNDIR"
cat "$RUNDIR/RUN.md"
wait
echo "sweep finished $(date)"
