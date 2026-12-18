#!/usr/bin/env bash
#SBATCH --job-name=zero_melo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --output=zero_melo_%j.out

# Zero-MELO on the iMiGUE test set with one Slurm task per GPU, followed by the
# final fusion. Each task processes every SLURM_NTASKS-th clip.
#
# Activate the Python environment first (sbatch passes it on to the job), then
# submit from the repository root:
#   MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct DATA_ROOT=/path/to/iMiGUE_processed_data \
#     sbatch scripts/slurm_run.sh
# Add --partition / --account as your cluster requires, --nodes=N to use more
# nodes, and MAX_SAMPLES=8 for a smoke test.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
if [[ ! -f "${REPO_ROOT}/run_imigue.py" ]]; then
  echo "Submit from the repository root or set REPO_ROOT (got: ${REPO_ROOT})" >&2
  exit 2
fi
export MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the Qwen2.5-VL-7B-Instruct directory}"
export DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the iMiGUE_processed_data directory}"
export PROTOCOL_CSV="${PROTOCOL_CSV:-${DATA_ROOT}/labels_test_protocol2.csv}"
export MAX_SAMPLES="${MAX_SAMPLES:-0}"
export RUN_DIR="${RUN_DIR:-${REPO_ROOT}/outputs/slurm/job${SLURM_JOB_ID}}"
export OUTPUT_JSONL="${RUN_DIR}/predictions.jsonl"
export REPO_ROOT
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${RUN_DIR}"
echo "[zero_melo] job=${SLURM_JOB_ID} tasks=${SLURM_NTASKS} run_dir=${RUN_DIR}"

# Each task sees one GPU (--gpus-per-task=1), so it always uses GPU id 0.
# SLURM_PROCID is expanded inside each task, hence the single quotes.
srun --ntasks="${SLURM_NTASKS}" --gpus-per-task=1 --label bash -c '
  exec python "${REPO_ROOT}/run_imigue.py" \
    --model_path "${MODEL_PATH}" \
    --data_root "${DATA_ROOT}" \
    --test_protocol_csv "${PROTOCOL_CSV}" \
    --max_samples "${MAX_SAMPLES}" \
    --num_nodes "${SLURM_NTASKS}" \
    --node_rank "${SLURM_PROCID}" \
    --gpu_ids 0 \
    --out_jsonl "${OUTPUT_JSONL}"'

# With more than one task, each task wrote predictions.nodeRR.jsonl.
# A missing task output makes cat fail, which stops the job.
if (( SLURM_NTASKS > 1 )); then
  parts=()
  for ((rank = 0; rank < SLURM_NTASKS; rank++)); do
    printf -v rank_text '%02d' "${rank}"
    parts+=("${RUN_DIR}/predictions.node${rank_text}.jsonl")
  done
  cat "${parts[@]}" > "${OUTPUT_JSONL}"
fi
echo "[zero_melo] inference done, $(wc -l < "${OUTPUT_JSONL}") records"

python "${REPO_ROOT}/evaluate.py" \
  --jsonl "${OUTPUT_JSONL}" \
  --per_class_csv "${RUN_DIR}/per_class.csv" \
  | tee "${RUN_DIR}/metrics.txt"
