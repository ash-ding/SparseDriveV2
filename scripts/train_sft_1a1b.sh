#!/usr/bin/env bash
# Stage-2 SFT with Module 1A (risk-stratified coarse filter) + Module 1B
# (visually-grounded velocity adapter), initialised from stage1.pth.
#
# Presets:
#   8x A100 80GB / 8x H100 : bash scripts/train_sft_1a1b.sh
#   8x A100 40GB           : BATCH_SIZE=6 bash scripts/train_sft_1a1b.sh
#   2x L40S                : GPUS=2 BATCH_SIZE=6 bash scripts/train_sft_1a1b.sh
#
# Extra arguments are forwarded to tools/train.py, e.g.
#   bash scripts/train_sft_1a1b.sh --resume-from work_dirs/.../latest.pth
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GPUS=${GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-12}
NUM_EPOCHS=${NUM_EPOCHS:-10}
CKPT_INTERVAL=${CKPT_INTERVAL:-2}
DATA_ROOT=${DATA_ROOT:-data/bench2drive/}
LOAD_FROM=${LOAD_FROM:-ckpt/sparsedrive_small_b2d_stage1.pth}
WORK_DIR=${WORK_DIR:-work_dirs/sparsedrive_stage2_sft_1a1b}
PORT=${PORT:-32220}
CONFIG=projects/configs/sparsedrive_stage2_sft_1a1b.py

# Normalise DATA_ROOT to end with a slash so "${DATA_ROOT}v1" is a real path.
if [[ -n "$DATA_ROOT" && "$DATA_ROOT" != */ ]]; then
    DATA_ROOT="${DATA_ROOT}/"
fi

# ---- Module 1A: risk-stratified coarse filter ----
export SPARSEDRIVE_RISK_STRATIFIED=1
export SPARSEDRIVE_K_STOP=2
export SPARSEDRIVE_K_SLOW=3
export SPARSEDRIVE_K_LEFT=0
export SPARSEDRIVE_K_RIGHT=0
# ---- Module 1B: visually-grounded velocity adapter ----
export SPARSEDRIVE_LON_VISUAL=1

# ---- config overrides (read by the SFT config) ----
export SFT_NUM_GPUS="$GPUS"
export SFT_BATCH_SIZE="$BATCH_SIZE"
export SFT_NUM_EPOCHS="$NUM_EPOCHS"
export SFT_CKPT_INTERVAL="$CKPT_INTERVAL"
export SFT_DATA_ROOT="$DATA_ROOT"
export SFT_LOAD_FROM="$LOAD_FROM"
if [[ -n "${SFT_LR:-}" ]]; then export SFT_LR; fi
if [[ -n "${SFT_FREEZE_PERCEPTION:-}" ]]; then export SFT_FREEZE_PERCEPTION; fi
if [[ -n "${SFT_WORKERS_PER_GPU:-}" ]]; then export SFT_WORKERS_PER_GPU; fi
export PORT

# ---- fail fast on missing inputs ----
missing=0
if [[ ! -f "$LOAD_FROM" ]]; then
    echo "[ERROR] Stage-1 checkpoint not found: $LOAD_FROM (set LOAD_FROM=...)" >&2
    missing=1
fi
if [[ ! -f data/infos/b2d_infos_train.pkl ]]; then
    echo "[ERROR] Missing data/infos/b2d_infos_train.pkl (run scripts/create_data_b2d.sh)" >&2
    missing=1
fi
if [[ ! -d "${DATA_ROOT}v1" ]]; then
    echo "[ERROR] Bench2Drive data not found: ${DATA_ROOT}v1 (see scripts/unpack_bench2drive.sh)" >&2
    missing=1
fi
if [[ "$missing" -ne 0 ]]; then
    exit 1
fi

GLOBAL_BS=$((GPUS * BATCH_SIZE))
ITERS_PER_EPOCH=$((234769 / GLOBAL_BS))
if [[ -n "${SFT_LR:-}" ]]; then
    LR_DESC="$SFT_LR (SFT_LR override)"
else
    LR_DESC="3e-4 * ${GLOBAL_BS}/96 (linear scaling)"
fi

echo "================ Stage-2 SFT (Module 1A + 1B) ================"
echo " config       : $CONFIG"
echo " gpus x bs    : ${GPUS} x ${BATCH_SIZE} = ${GLOBAL_BS} (original: 96)"
echo " epochs       : ${NUM_EPOCHS} (${ITERS_PER_EPOCH} iters/epoch, $((ITERS_PER_EPOCH * NUM_EPOCHS)) total)"
echo " ckpt every   : ${CKPT_INTERVAL} epoch(s)"
echo " lr           : ${LR_DESC}"
echo " data_root    : ${DATA_ROOT}"
echo " load_from    : ${LOAD_FROM}"
echo " work_dir     : ${WORK_DIR}"
echo " port         : ${PORT}"
echo " 1A quotas    : stop=${SPARSEDRIVE_K_STOP} slow=${SPARSEDRIVE_K_SLOW} left=${SPARSEDRIVE_K_LEFT} right=${SPARSEDRIVE_K_RIGHT}"
echo " 1B lon visual: ${SPARSEDRIVE_LON_VISUAL}"
echo "=============================================================="

bash ./tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$WORK_DIR" --deterministic "$@"
