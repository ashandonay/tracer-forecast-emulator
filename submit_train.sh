#!/usr/bin/env bash
# Submit / launch NN emulator training — one job (or local process) per tracer.
#
# Auto-detects SLURM (sbatch). On NERSC Perlmutter submits GPU jobs; elsewhere
# (or with --local) runs train.py directly. Scratch paths follow $SCRATCH
# (same convention as ~/bedcosmo/submit.sh).
#
# Usage:
#   bash submit_train.sh --analysis bao --quantity config --epochs 5000
#   bash submit_train.sh --analysis bao --data-release dr1 --quantity config \
#       --cosmo-model base --nn-model dr1_base_config --data-dir v2
#   bash submit_train.sh --tracers "BGS LRG2" --queue debug --time 00:30:00 \
#       --analysis bao --data-release dr1 --quantity config --nn-model dr1_base_config \
#       --data-dir v2 --epochs 500
#   bash submit_train.sh --local --tracers BGS --analysis bao --quantity config \
#       --epochs 100
#   bash submit_train.sh --analysis shapefit --quantity mean --lr 1e-3 --scheduler-type cosine
#
# Options (consumed here; everything else is forwarded to train.py):
#   --time HH:MM:SS    walltime per SLURM job     (default: 01:00:00; shared max 04:00:00)
#   --queue Q          SLURM queue                (default: regular)
#                      shared: --gpus-per-task=1 + 32 CPUs; regular/debug: --gpus-per-node=1 + 32 CPUs
#   --tracers "A B C"  space-separated subset     (default: all 6 DR1 bins)
#   --tracer-bin NAME  train a single tracer      (alias for --tracers NAME)
#   --parallel N       --local only: run N tracers CONCURRENTLY (default 1, i.e.
#                      the previous sequential behaviour). Six tracers take
#                      ~50 min sequentially and ~12 min at --parallel 6; the nets
#                      are tiny (~1.3k params, 8k x 3 inputs, ~340 MB of GPU per
#                      process) and launch-bound, so they barely contend. Each
#                      job still gets its own log; with N > 1 they go to file
#                      only, since concurrent tees interleave unreadably.
#                      Ignored under SLURM, which already parallelises by job.
#   --gpu ID           --local only: CUDA_VISIBLE_DEVICES for every job
#                      (default 0). This box shares GPU 1 with another user, so
#                      the default deliberately does NOT spread across devices.
#   --local            force local execution even if sbatch is available
#   --slurm            force SLURM submission even if sbatch is not detected
#   (default: auto-detect based on sbatch availability)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Every Python this script starts imports tracer_forecast_emulator from THIS
# checkout, not whichever one the editable install points at.
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

# Ensure SCRATCH is set (logs, MLflow, models — same as ~/bedcosmo/submit.sh).
if [[ -z "${SCRATCH:-}" ]]; then
    export SCRATCH="$HOME/scratch"
    echo "SCRATCH was unset; set to: $SCRATCH"
fi
# Logs live under the analysis subtree ({analysis}/logs), matching
# {analysis}/training_data and {analysis}/models. Pre-scan the args for
# --analysis because LOG_DIR is needed before the main parse loop runs;
# the fallback matches train.py's own --analysis default.
_LOG_ANALYSIS="shapefit"
for ((_i = 1; _i <= $#; _i++)); do
    if [[ "${!_i}" == "--analysis" ]]; then
        _j=$((_i + 1)); _LOG_ANALYSIS="${!_j:-$_LOG_ANALYSIS}"; break
    fi
done
LOG_DIR="${TFE_DATA_ROOT:-${SCRATCH}/tracer-forecast-emulator}/${_LOG_ANALYSIS}/logs"

# ── Defaults ──
TIME="01:00:00"
QUEUE="regular"
TRACERS="BGS LRG1 LRG2 LRG3_ELG1 ELG2 QSO"
PARALLEL=1
GPU_ID=0
FORCE_LOCAL=false
FORCE_SLURM=false

# ── Parse SLURM / mode flags vs train.py flags ──
TRAIN_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time)
            TIME="$2"; shift 2 ;;
        --queue)
            QUEUE="$2"; shift 2 ;;
        --tracers)
            if [[ $# -ge 2 && ! "$2" =~ ^-- ]]; then
                TRACERS="$2"; shift 2
            else
                shift
            fi
            ;;
        --tracer-bin)
            TRACERS="$2"; shift 2 ;;
        --parallel)
            PARALLEL="$2"; shift 2 ;;
        --gpu)
            GPU_ID="$2"; shift 2 ;;
        --local)
            FORCE_LOCAL=true; shift ;;
        --slurm)
            FORCE_SLURM=true; shift ;;
        *)
            TRAIN_ARGS+=("$1"); shift ;;
    esac
done

if [[ ${#TRAIN_ARGS[@]} -eq 0 ]]; then
    echo "Usage: bash submit_train.sh [--time HH:MM:SS] [--queue Q] [--tracers \"A B ...\"]"
    echo "                            [--local|--slurm] [--parallel N] [--gpu ID] [train.py args ...]"
    echo "  One GPU job/process per tracer (default: all 6 DR1 bins)."
    echo "  Use --tracers or --tracer-bin to restrict to a subset."
    echo "  Mode: auto (sbatch if present), or --local / --slurm."
    echo "  --local only: --parallel N runs N tracers at once (default 1);"
    echo "                --gpu ID pins CUDA_VISIBLE_DEVICES (default 0)."
    exit 1
fi

if [[ "$FORCE_LOCAL" == true && "$FORCE_SLURM" == true ]]; then
    echo "Error: --local and --slurm are mutually exclusive" >&2
    exit 1
fi

if [[ "$FORCE_LOCAL" == true ]]; then
    EXECUTION_MODE="local"
elif [[ "$FORCE_SLURM" == true ]]; then
    EXECUTION_MODE="slurm"
elif command -v sbatch &>/dev/null; then
    EXECUTION_MODE="slurm"
else
    EXECUTION_MODE="local"
fi

mkdir -p "$LOG_DIR"

_time_to_secs() {
    local t="$1" h m s
    IFS=: read -r h m s <<< "$t"
    echo $((10#${h:-0} * 3600 + 10#${m:-0} * 60 + 10#${s:-0}))
}

_activate_emulator_env() {
    if [[ "${CONDA_DEFAULT_ENV:-}" == "emulator" ]]; then
        echo "Using existing conda environment: emulator"
        return 0
    fi
    local conda_base=""
    if [[ -n "${CONDA_PREFIX:-}" && "$CONDA_PREFIX" == *"/envs/"* ]]; then
        conda_base="${CONDA_PREFIX%/envs/*}"
    else
        conda_base="$(conda info --base 2>/dev/null || true)"
    fi
    if [[ -n "$conda_base" && -f "$conda_base/etc/profile.d/conda.sh" ]]; then
        # shellcheck source=/dev/null
        source "$conda_base/etc/profile.d/conda.sh"
    else
        eval "$(conda shell.bash hook 2>/dev/null)" || {
            echo "Error: conda not found. Activate the emulator env first: conda activate emulator" >&2
            exit 1
        }
    fi
    conda activate emulator
    echo "Activated conda environment: emulator"
    if [[ -n "${CONDA_PREFIX:-}" && -d "$CONDA_PREFIX/lib" ]]; then
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}

submit_one_job() {
    local job_name="$1"
    local tracer_bin="$2"
    shift 2
    local -a args=("$@")

    local args_str="${args[*]}"
    if [[ -n "$tracer_bin" ]]; then
        args_str="${args_str} --tracer-bin ${tracer_bin}"
    fi

    echo "Submitting $job_name: time=$TIME, queue=$QUEUE"
    echo "train.py args: $args_str"

    local -a sbatch_extra_args=()
    local -a sbatch_gpu_args
    if [[ "$QUEUE" == "shared" ]]; then
        # Shared GPU: partial-node allocation. Do NOT use -N 1 or --mem=0 (full node);
        # those pass --test-only but fail real submission on gpu_shared_ss11.
        sbatch_gpu_args=(--gpus-per-task=1 --cpus-per-task=32)
        echo "SLURM resources: 1 GPU, 32 CPUs (--gpus-per-task, shared queue)"
    else
        sbatch_extra_args=(-N 1 --mem=0)
        sbatch_gpu_args=(--gpus-per-node=1 --cpus-per-task=32)
        echo "SLURM resources: 1 GPU, 32 CPUs (--gpus-per-node)"
    fi

    local batch_script
    batch_script=$(mktemp /tmp/emulator_train_XXXXXX.sh)
    cat > "$batch_script" << 'INNEREOF'
#!/bin/bash
set -euo pipefail

# Combined log file (stdout + stderr)
JOB_LOG="__LOG_DIR__/${SLURM_JOB_ID}_${SLURM_JOB_NAME}.log"
mkdir -p "__LOG_DIR__"
touch "$JOB_LOG"
exec > >(tee -a "$JOB_LOG") 2>&1

echo "=========================================="
echo "SLURM Job Started"
echo "=========================================="
echo "Job ID:       $SLURM_JOB_ID"
echo "Job Name:     $SLURM_JOB_NAME"
echo "Node:         $(hostname)"
echo "Tracer:       __TRACER__"
echo "SCRATCH:      ${SCRATCH:-<unset>}"
echo "Start Time:   $(date '+%Y-%m-%d %H:%M:%S')"
echo "Args:         __TRAIN_ARGS__"
echo "=========================================="
echo ""

module load conda
conda activate emulator

# mpi4py (ABI build) has no bundled MPI; provide Cray MPICH's libmpi.so.12.
# Needed for post-training eval (desilike import). Disable GPU MPI (no GTL lib).
module load cray-mpich-abi
export MPICH_GPU_SUPPORT_ENABLED=0
export LD_LIBRARY_PATH="${CRAY_MPICH_DIR}/lib-abi-mpich:${LD_LIBRARY_PATH:-}"

cd __SCRIPT_DIR__

python __SCRIPT_DIR__/src/tracer_forecast_emulator/train.py __TRAIN_ARGS__

echo ""
echo "Training complete."
echo "End: $(date)"
INNEREOF

    sed -i "s|__LOG_DIR__|$LOG_DIR|g" "$batch_script"
    sed -i "s|__SCRIPT_DIR__|$SCRIPT_DIR|g" "$batch_script"
    sed -i "s|__TRACER__|${tracer_bin:-<none>}|g" "$batch_script"
    sed -i "s|__TRAIN_ARGS__|$args_str|g" "$batch_script"

    sbatch \
        --job-name="$job_name" \
        -A desi \
        -C gpu \
        -q "$QUEUE" \
        "${sbatch_extra_args[@]}" \
        --ntasks=1 \
        "${sbatch_gpu_args[@]}" \
        -t "$TIME" \
        -o /dev/null \
        -e /dev/null \
        "$batch_script"
}

# Runs train.py for one tracer. With PARALLEL > 1 the caller backgrounds this,
# so it must not write to the terminal: N concurrent tee streams interleave into
# something unreadable. Sequential runs keep the live tee they always had.
run_one_local() {
    local job_name="$1"
    local tracer_bin="$2"
    shift 2
    local -a args=("$@")

    if [[ -n "$tracer_bin" ]]; then
        args+=(--tracer-bin "$tracer_bin")
    fi

    local timestamp
    timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
    local log_file="${LOG_DIR}/${timestamp}_${job_name}.log"

    echo "Launching local $job_name"
    echo "train.py args: ${args[*]}"
    echo "Logging to: $log_file"

    cd "$SCRIPT_DIR"
    # Prefer env python if already in emulator; else rely on PATH after activate.
    local py="${CONDA_PREFIX:-}/bin/python"
    if [[ ! -x "$py" ]]; then
        py="python"
    fi
    if (( PARALLEL > 1 )); then
        "$py" "$SCRIPT_DIR/src/tracer_forecast_emulator/train.py" "${args[@]}" >> "$log_file" 2>&1
    else
        "$py" "$SCRIPT_DIR/src/tracer_forecast_emulator/train.py" "${args[@]}" > >(tee -a "$log_file") 2>&1
    fi
}

read -r -a TRACER_NAMES <<< "$TRACERS"
if [[ ${#TRACER_NAMES[@]} -eq 0 ]]; then
    echo "Error: no tracers given"
    exit 1
fi

# Optional job-name tags from common train.py flags.
ANALYSIS="train"
QUANTITY=""
COSMO_MODEL=""
NN_MODEL=""
MLFLOW_EXP=""
for ((i = 0; i < ${#TRAIN_ARGS[@]}; i++)); do
    case "${TRAIN_ARGS[i]}" in
        --analysis)     ANALYSIS="${TRAIN_ARGS[i + 1]:-train}" ;;
        --quantity)     QUANTITY="${TRAIN_ARGS[i + 1]:-}" ;;
        --cosmo-model)  COSMO_MODEL="${TRAIN_ARGS[i + 1]:-}" ;;
        --nn-model)     NN_MODEL="${TRAIN_ARGS[i + 1]:-}" ;;
        --mlflow-exp)   MLFLOW_EXP="${TRAIN_ARGS[i + 1]:-}" ;;
    esac
done

echo "=== emulator train: analysis=$ANALYSIS quantity=${QUANTITY:-<default>} cosmo=${COSMO_MODEL:-<default>} nn_model=${NN_MODEL:-<default>} ==="
echo "Execution mode: $EXECUTION_MODE"
echo "SCRATCH: $SCRATCH"
echo "Logs: $LOG_DIR"
echo "One job/process per tracer: ${TRACER_NAMES[*]}"
echo "Shared train.py args: ${TRAIN_ARGS[*]}"

# Register the MLflow experiment ONCE, here, before any job forks.
#
# MLflow's file backend resolves a name to an id by listing the store and
# creating the experiment if absent -- not atomically. N jobs starting together
# all look, all miss, and several create their own directory, so one --parallel
# run ends up split across two experiments sharing a name (and a job that loses
# the race falls back to 'Default' entirely). Both happened on a --parallel 6
# launch into a new experiment name; consolidating afterwards means moving run
# directories and rewriting artifact_uri by hand.
#
# Same reason the shared v{N} is resolved once on the login node rather than
# letting each job auto-increment. SLURM parallelises by job too, so this is not
# local-only.
if [[ -n "${MLFLOW_EXP:-}" ]]; then
    _activate_emulator_env
    if python - "$ANALYSIS" "$MLFLOW_EXP" <<'_PY'
import sys
import mlflow
from tracer_forecast_emulator.util import mlflow_tracking_uri

analysis, name = sys.argv[1], sys.argv[2]
mlflow.set_tracking_uri(mlflow_tracking_uri(analysis))
exp = mlflow.get_experiment_by_name(name)
eid = exp.experiment_id if exp is not None else mlflow.create_experiment(name)
print(f"MLflow experiment '{name}' -> id {eid}")
_PY
    then :; else
        echo "Error: could not register MLflow experiment '$MLFLOW_EXP'" >&2
        exit 1
    fi
fi
if [[ "$EXECUTION_MODE" == "slurm" ]]; then
    echo "SLURM: time=$TIME, queue=$QUEUE"
fi
echo

if [[ "$EXECUTION_MODE" == "slurm" ]]; then
    if ! command -v sbatch &>/dev/null; then
        echo "Error: --slurm requested but sbatch not found on PATH" >&2
        exit 1
    fi
    if [[ "$QUEUE" == "shared" ]]; then
        max_shared_secs=$((4 * 3600))
        req_secs=$(_time_to_secs "$TIME")
        if (( req_secs > max_shared_secs )); then
            echo "Error: shared GPU queue max walltime is 04:00:00 (requested $TIME)." >&2
            echo "Use --queue regular for longer jobs, or reduce --time." >&2
            exit 1
        fi
    fi
    for NAME in "${TRACER_NAMES[@]}"; do
        JOB_NAME="train_${ANALYSIS}"
        [[ -n "$QUANTITY" ]] && JOB_NAME+="_${QUANTITY}"
        [[ -n "$COSMO_MODEL" ]] && JOB_NAME+="_${COSMO_MODEL}"
        [[ -n "$NN_MODEL" ]] && JOB_NAME+="_${NN_MODEL}"
        JOB_NAME+="_${NAME}"
        submit_one_job "$JOB_NAME" "$NAME" "${TRAIN_ARGS[@]}"
    done
    echo
    echo "All jobs submitted (${#TRACER_NAMES[@]} tracers)."
else
    _activate_emulator_env
    if ! [[ "$PARALLEL" =~ ^[0-9]+$ ]] || (( PARALLEL < 1 )); then
        echo "Error: --parallel must be a positive integer (got '$PARALLEL')" >&2
        exit 1
    fi
    # Every job on one device by default. Spreading across GPUs is NOT the
    # default: GPU 1 on this box carries another user's long-running job, and
    # these nets are small enough that one card is no constraint.
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "Local: GPU $GPU_ID, $PARALLEL job(s) at a time"

    declare -a _pids=() _names=()
    _reap() {  # wait for the oldest running job and record its outcome
        local pid="${_pids[0]}" name="${_names[0]}" rc=0
        wait "$pid" || rc=$?
        _pids=("${_pids[@]:1}"); _names=("${_names[@]:1}")
        if (( rc != 0 )); then
            FAILED+=("$name (rc=$rc)")
            echo "  FAILED: $name (rc=$rc)"
        else
            echo "  done: $name"
        fi
    }

    declare -a FAILED=()
    for NAME in "${TRACER_NAMES[@]}"; do
        JOB_NAME="train_${ANALYSIS}"
        [[ -n "$QUANTITY" ]] && JOB_NAME+="_${QUANTITY}"
        [[ -n "$COSMO_MODEL" ]] && JOB_NAME+="_${COSMO_MODEL}"
        [[ -n "$NN_MODEL" ]] && JOB_NAME+="_${NN_MODEL}"
        JOB_NAME+="_${NAME}"
        if (( PARALLEL > 1 )); then
            # Throttle to PARALLEL in flight, reaping the oldest when full.
            while (( ${#_pids[@]} >= PARALLEL )); do _reap; done
            run_one_local "$JOB_NAME" "$NAME" "${TRAIN_ARGS[@]}" &
            _pids+=("$!"); _names+=("$NAME")
            echo "  started: $NAME (pid $!)"
        else
            if ! run_one_local "$JOB_NAME" "$NAME" "${TRAIN_ARGS[@]}"; then
                FAILED+=("$NAME")
            fi
        fi
    done
    while (( ${#_pids[@]} > 0 )); do _reap; done

    echo
    # A bare `wait` returns only the LAST job's status, so a crashed tracer
    # would be reported as success. Each job's status is collected above.
    if (( ${#FAILED[@]} > 0 )); then
        echo "FAILED (${#FAILED[@]}/${#TRACER_NAMES[@]}): ${FAILED[*]}"
        echo "Logs: $LOG_DIR"
        exit 1
    fi
    echo "All local runs finished (${#TRACER_NAMES[@]} tracers)."
fi
