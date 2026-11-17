#!/bin/bash
# Fan a BAO MCMC sweep out across processes, one per (tracer, seed).
#
# `mcmc.py` loops tracers and seeds SERIALLY inside one process, and every
# chain is single-core, so a 6x5 sweep is ~126 h of wall clock spent using one
# of 64 available cores. Forking one process per chain turns that into ~4 h.
# This mirrors shapefit/run_mcmc_sweep.sh, which is why its sweeps finish in
# hours; the BAO side simply never had the equivalent.
#
#   ./run_mcmc_sweep.sh                                  # config, gaussxi+bundle
#   SPACE=fourier COV=analytic WINDOWED=1 MARG=1 ./run_mcmc_sweep.sh
#   TRACERS="LRG1 LRG2" SEEDS="42 43" ./run_mcmc_sweep.sh
#   COSMO=dr1_map ./run_mcmc_sweep.sh                   # D@MAP validation
#
# DETACH IT for anything long. The jobs are children of this shell and it
# blocks on `wait`, so killing the shell kills all 30 -- which is exactly what
# happened on 2026-08-27: the launching CLI exited ~1 min in and the sweep died
# without writing a single json. Run it under setsid, redirected to a file:
#
#   setsid nohup env SPACE=fourier COV=analytic WINDOWED=1 MARG=1 \
#       ./run_mcmc_sweep.sh > sweep.out 2>&1 < /dev/null &
#
# Chains now checkpoint to bao/chains_fourier/*_partial.npz every 5%, so even a
# hard kill leaves the raw chain recoverable rather than nothing.
#
# Each job writes its OWN json; they are merged at the end, so a crashed job
# costs one chain instead of the sweep. Per-entry provenance survives the merge.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Every Python this script starts imports tracer_forecast_emulator from THIS
# checkout, not whichever one the editable install points at.
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-$HOME/miniconda3/envs/emulator/bin/python}"

TRACERS="${TRACERS:-BGS LRG1 LRG2 LRG3_ELG1 ELG2 QSO}"
SEEDS="${SEEDS:-42 43 44 45 46}"
SPACE="${SPACE:-config}"
COV="${COV:-both}"
NITER="${NITER:-3000}"
BURN="${BURN:-0.3}"
WINDOWED="${WINDOWED:-0}"      # fourier only; needs a thecov kernel per tracer
MARG="${MARG:-0}"              # fourier only; config marginalises unconditionally
# Where the THEORY is evaluated, BOTH frames. Defaults to fiducial, unlike
# shapefit's runner which defaults to dr1_map -- BAO's alphas are ratios TO
# the fiducial, so that is the measurement frame (S102). dr1_map is DESI's
# published BAO-alone MAP; the kernels and window stay fiducial regardless.
COSMO="${COSMO:-fiducial}"

EXTRA="--cosmology $COSMO"
[ "$WINDOWED" = "1" ] && EXTRA="$EXTRA --windowed"
[ "$MARG" = "1" ] && EXTRA="$EXTRA --marg-linear"

LOGDIR="$("$PY" -c "from tracer_forecast_emulator.util import logs_dir; print(logs_dir('bao'))")"
RUNDIR="$LOGDIR/mcmc_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUNDIR"

# --save-chain is fourier-only and mcmc.py now refuses it elsewhere; config
# keeps no chains, so asking for them there would abort every job.
# It takes a PATH (as shapefit's does) pointing into THIS sweep's RUNDIR, so
# the chains, their in-flight checkpoints and the result json all land together
# and two concurrent sweeps cannot overwrite each other's files.
# MUST come after RUNDIR is defined -- built above, $RUNDIR expands empty and
# every chain silently lands in the CWD instead.
[ "$SPACE" = "fourier" ] && EXTRA="$EXTRA --save-chain $RUNDIR/chain"

# One BLAS thread per process. Without this each job spawns its own pool and
# 30 jobs oversubscribe 64 cores, which is SLOWER than running them serially.
# JAX_PLATFORMS=cpu silences the CUDA plugin traceback on a GPU-less box.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       JAX_PLATFORMS=cpu MPLBACKEND=Agg
# mcmc.py imports scipy.special before anything pulls in conda's libstdc++, so
# as __main__ it needs the env's lib dir ahead of the system one.
export LD_LIBRARY_PATH="$(dirname "$PY")/../lib:${LD_LIBRARY_PATH:-}"

njobs=0
for t in $TRACERS; do
  for s in $SEEDS; do
    njobs=$((njobs + 1))
    ( cd "$HERE" && "$PY" mcmc.py \
        --space "$SPACE" --cov "$COV" \
        --tracers "$t" --seeds "$s" \
        --max-iterations "$NITER" --burnin-frac "$BURN" \
        $EXTRA \
        --out "$RUNDIR/mcmc_${SPACE}_${t}_seed${s}.json" \
    ) > "$RUNDIR/${t}_seed${s}.log" 2>&1 &
  done
done

echo "launched $njobs jobs -> $RUNDIR"
echo "pid $$ -- if this shell dies the jobs die with it; launch under setsid"
wait
echo "all jobs finished $(date)"

# Merge per-job jsons into one cache. Done HERE rather than by mcmc.py because
# concurrent writers to a shared file would race and lose chains.
"$PY" - "$RUNDIR" "$SPACE" "$TRACERS" "$SEEDS" <<'PYMERGE'
import json, sys, glob, os
rundir, space = sys.argv[1], sys.argv[2]
want = {(t, s) for t in sys.argv[3].split() for s in sys.argv[4].split()}
out, n = {}, 0
for f in sorted(glob.glob(os.path.join(rundir, f"mcmc_{space}_*.json"))):
    d = json.load(open(f))
    for t, covs in d.items():
        if t == "_meta":
            out.setdefault("_meta", d["_meta"]); continue
        for cov, entry in covs.items():
            dst = out.setdefault(t, {}).setdefault(cov, {})
            for k, v in entry.items():
                dst[k] = v            # seeds accumulate; _meta is overwritten alike
                n += k != "_meta"
merged = os.path.join(rundir, f"mcmc_{space}_MERGED.json")
json.dump(out, open(merged, "w"), indent=2)
print(f"merged {n} seed entries -> {merged}")

# A glob merge cannot tell a finished sweep from one that lost jobs, and a
# partial cache that looks complete is how a short or crashed chain ends up
# quoted as a result. Check against what was actually launched.
got = {(t, k) for t, covs in out.items() if t != "_meta"
       for cov, e in covs.items() for k in e if k != "_meta"}
missing = sorted(want - got)
if missing:
    print(f"\nINCOMPLETE: {len(missing)} of {len(want)} (tracer, seed) jobs "
          f"produced no result:")
    for t, sd in missing:
        log = os.path.join(rundir, f"{t}_seed{sd}.log")
        tail = ""
        if os.path.exists(log):
            lines = [l.rstrip() for l in open(log, errors="replace")
                     if l.strip()]
            tail = lines[-1][:90] if lines else "(empty log)"
        print(f"  {t:12s} seed {sd:4s}  {tail}")
    print("\nDo NOT copy this over the production cache -- rerun the missing "
          "jobs into the same RUNDIR and re-merge.")
    sys.exit(1)
print("all launched jobs accounted for.")
print("Review it, then copy over the production cache if you want it to land.")
PYMERGE
