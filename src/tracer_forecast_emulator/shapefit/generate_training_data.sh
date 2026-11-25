#!/usr/bin/env bash
# Generate ShapeFit emulator training data for all tracer bins, one per
# invocation of the per-quantity generator, all written into the SAME version
# folder so they form one coherent dataset. Output tree:
#   shapefit/training_data/{data_release}/{cosmo_model}/{quantity}/v{N}/{tracer}_{train,test}.npz
#
# Usage (from anywhere):
#   shapefit/generate_training_data.sh [options]
#
# Options (all have defaults):
#   --quantity     covar | mean            (default: covar)
#                    covar -> generate_covar_data.py (errors: sigma/rho); the
#                             folder is the generator's own quantity: covar/
#                             (DESI's fiducial coordinates, the default) or
#                             covar_thetacoords/ under `-- --coords theta`
#                    mean  -> generate_mean_data.py     (qiso,qap,f_sigmar,m)
#   --data-release      dr1                      (default: dr1) anchors N_tracers box
#   --cosmo-model  base | base_w | base_w_wa (default: base)
#   --n-samples    LHS draws per tracer     (default: 5000)
#   --workers      spawn-Pool processes     (default: 32; each pinned to 1 BLAS
#                                            thread, so scale toward ncores)
#   --version      shared v{N} folder       (default: auto = next free v{N}, no
#                                            overwrite; pin a number to target a
#                                            specific/existing version)
#   --tracers      space-separated subset   (default: all 6 DR1 bins)
#   --save-path    override save root       (default: $SCRATCH default path)
#   --             everything after is passed through to the generator
#
# Examples:
#   shapefit/generate_training_data.sh --cosmo-model base --n-samples 64 --workers 8 --version 99
#   shapefit/generate_training_data.sh --quantity mean --n-samples 10000
set -euo pipefail

# --- env (emulator conda env; cwd must be the shapefit/ dir) ----------------
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
# Every Python this script starts imports tracer_forecast_emulator from THIS
# checkout, not whichever one the editable install points at.
export PYTHONPATH="$(cd "$HERE/../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PYBIN="${PYBIN:-$HOME/miniconda3/envs/emulator/bin/python}"
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/emulator/lib:${LD_LIBRARY_PATH:-}"

# --- defaults ---------------------------------------------------------------
QUANTITY="covar"
DATA_RELEASE="dr1"
COSMO_MODEL="base"
N_SAMPLES=5000
WORKERS=32          # workers are pinned to 1 BLAS thread each; scale toward ncores
VERSION=""          # empty => auto-resolve the next free v{N} once for the batch
TRACERS="BGS LRG1 LRG2 LRG3 ELG2 QSO"
SAVE_PATH=""
EXTRA=()

# --- arg parse --------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quantity)    QUANTITY="$2"; shift 2 ;;
    --data-release)     DATA_RELEASE="$2"; shift 2 ;;
    --cosmo-model) COSMO_MODEL="$2"; shift 2 ;;
    --n-samples)   N_SAMPLES="$2"; shift 2 ;;
    --workers)     WORKERS="$2"; shift 2 ;;
    --version)     VERSION="$2"; shift 2 ;;
    --tracers)     TRACERS="$2"; shift 2 ;;
    --save-path)   SAVE_PATH="$2"; shift 2 ;;
    --)            shift; EXTRA=("$@"); break ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

case "$QUANTITY" in
  covar) GENERATOR="generate_covar_data.py" ;;
  mean)  GENERATOR="generate_mean_data.py" ;;
  *) echo "ERROR: --quantity must be covar or mean (got '$QUANTITY')" >&2; exit 2 ;;
esac

save_args=()
[[ -n "$SAVE_PATH" ]] && save_args=(--save-path "$SAVE_PATH")

# The covar folder comes from the generator's own argument resolution (--coords
# and its default included), per tracer, so the version is counted in the
# folder the tracers are actually written to. A batch whose tracers resolve to
# different folders cannot share one v{N}, so it is refused.
if [[ "$QUANTITY" == "covar" ]]; then
  QUANTITY="$("$PYBIN" - "$TRACERS" "${EXTRA[@]}" <<'PY'
import sys
from tracer_forecast_emulator.shapefit import generate_covar_data as gcd
tracers, *extra = sys.argv[1:]
got = {t: gcd._quantity(gcd._build_arg_parser().parse_args(
           ["--tracer-bin", t, *extra])) for t in tracers.split()}
if len(set(got.values())) != 1:
    sys.exit(f"tracers resolve to different quantities {got}; run them as "
             f"separate batches")
print(next(iter(got.values())))
PY
)"
  if [[ -z "$QUANTITY" ]]; then
    echo "ERROR: could not resolve the covar quantity folder." >&2
    exit 1
  fi
fi

# Resolve the version ONCE up front so all tracers land in the same folder.
# Default (empty) = next free v{N} via util._next_version (no overwrite). All
# tracers share one v{N} dir (distinguished by the {tracer}_ file prefix), so we
# must NOT let each per-tracer save_dataset() call auto-increment on its own.
if [[ -z "$VERSION" ]]; then
  VERSION="$("$PYBIN" - "$QUANTITY" "$COSMO_MODEL" "$DATA_RELEASE" "$SAVE_PATH" <<'PY'
import sys
from tracer_forecast_emulator.util import get_default_save_path, _next_version
quantity, cosmo_model, data_release, save_path = sys.argv[1:5]
root = save_path or get_default_save_path(
    analysis="shapefit", quantity=quantity, cosmo_model=cosmo_model,
    data_release=data_release)
print(_next_version(root))
PY
)"
  echo "Auto-resolved version: v$VERSION (next free, no overwrite)"
fi

# Fail loudly rather than scatter the batch across per-tracer auto-increments.
if ! [[ "$VERSION" =~ ^[0-9]+$ ]]; then
  echo "ERROR: could not resolve a numeric version (got '$VERSION'). " \
       "Set \$SCRATCH, or pass --save-path / --version explicitly. " \
       "If the snippet above raised, that is the real cause -- read its " \
       "traceback rather than this line." >&2
  exit 1
fi

# Log into the per-analysis logs/ dir rather than wherever the caller happened
# to redirect. The driver is the only place that CAN name the file correctly,
# since the version may have been auto-resolved just above. tee keeps stdout
# live so an interactive run still shows progress.
LOG_FILE="$("$PYBIN" - "$QUANTITY" "$VERSION" <<'PYLOG'
import os, sys
from tracer_forecast_emulator.util import logs_dir
quantity, version = sys.argv[1:3]
print(os.path.join(logs_dir("shapefit"), f"shapefit_{quantity}_v{version}.log"))
PYLOG
)"
if [[ -z "$LOG_FILE" ]]; then
  echo "ERROR: could not resolve the log path via util.logs_dir." >&2
  exit 1
fi
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== $GENERATOR: quantity=$QUANTITY data_release=$DATA_RELEASE model=$COSMO_MODEL n=$N_SAMPLES workers=$WORKERS version=v$VERSION ==="
echo "Tracers: $TRACERS"
echo "Log: $LOG_FILE"
echo

for T in $TRACERS; do
  echo "----------------------------------------------------------------------"
  echo "  $T   ($(date '+%H:%M:%S'))"
  echo "----------------------------------------------------------------------"
  "$PYBIN" "$GENERATOR" \
    --data-release "$DATA_RELEASE" --tracer-bin "$T" --cosmo-model "$COSMO_MODEL" \
    --n-samples "$N_SAMPLES" --workers "$WORKERS" --version "$VERSION" \
    "${save_args[@]}" "${EXTRA[@]}"
  echo
done

echo "=== done: all tracers written to .../shapefit/training_data/$DATA_RELEASE/$COSMO_MODEL/$QUANTITY/v$VERSION/ ==="
