#!/usr/bin/env bash
set -euo pipefail

unset LD_LIBRARY_PATH
source /karunaka/venvs/automario/bin/activate
cd /karunaka/MLproject2026-AutoMario

ENV_ID="${ENV_ID:-SuperMarioBros-1-1-v0}"
WORKERS="${WORKERS:-8}"
OUT_DIR="${OUT_DIR:-/thl2/karunaka/automario-noisy}"
LOG_DIR="${OUT_DIR}/logs/"
MODEL_DIR="${OUT_DIR}/trained_models/"
CKPT_DIR="${OUT_DIR}/checkpoints/"
BASE_MODEL="/karunaka/MLproject2026-AutoMario/trained_models/SuperMarioBros-v0.dat"

mkdir -p "${LOG_DIR}" "${MODEL_DIR}" "${CKPT_DIR}"

exec python main.py \
  --env "${ENV_ID}" \
  --workers "${WORKERS}" \
  --gpu-ids 0 \
  --amsgrad \
  -lrs \
  --follow-prob 0.7 \
  --burst-prob 0.02 \
  --delay-min 3 \
  --delay-max 10 \
  --burst-min 3 \
  --burst-max 15 \
  --load-model-path "${BASE_MODEL}" \
  --save-model-dir "${MODEL_DIR}" \
  --log-dir "${LOG_DIR}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --checkpoint-interval 10 \
  --resume \
  --early-stop-patience 60 \
  --early-stop-min-delta 25.0 \
  --early-stop-window 20 \
  "$@"
