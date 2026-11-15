#!/usr/bin/env bash
set -euo pipefail

# Two-stage search only: broad architecture/HPO followed by local refinement.
REPO_ID="${REPO_ID:?Set REPO_ID to the LeRobot repo id}"
STATS_PATH="${STATS_PATH:?Set STATS_PATH to the training statistics YAML}"
SPLIT_PATH="${SPLIT_PATH:-}"

OUTPUT_DIR="${OUTPUT_DIR:-output/tianyi_two_stage_v2}"
BROAD_TRIALS="${BROAD_TRIALS:-50}"
NARROW_TRIALS="${NARROW_TRIALS:-30}"
MAX_EPOCHS="${MAX_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-16}"
VAL_RATIO="${VAL_RATIO:-0.1}"
PRECISION="${PRECISION:-bf16-mixed}"
SEED="${SEED:-42}"
SPLIT_SEED="${SPLIT_SEED:-42}"

mkdir -p "$OUTPUT_DIR"
split_args=()
if [[ -n "$SPLIT_PATH" ]]; then
    mkdir -p "$(dirname "$SPLIT_PATH")"
    split_args=(--split-path "$SPLIT_PATH")
fi

common_args=(
    --repo-id "$REPO_ID"
    --stats-path "$STATS_PATH"
    --output-dir "$OUTPUT_DIR"
    --max-epochs "$MAX_EPOCHS"
    --batch-size "$BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --val-ratio "$VAL_RATIO"
    --precision "$PRECISION"
    --seed "$SEED"
    --split-seed "$SPLIT_SEED"
    "${split_args[@]}"
)

echo "Running broad search: ${BROAD_TRIALS} trials"
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_optuna \
    --search-mode broad \
    --study-name tianyi_broad \
    --n-trials "$BROAD_TRIALS" \
    "${common_args[@]}"

echo "Running narrow search: ${NARROW_TRIALS} trials"
uv run --frozen --extra train -m \
    vla_bc_policy_temporal.app.train_tianyi_bc_policy_optuna \
    --search-mode narrow \
    --study-name tianyi_narrow \
    --base-study-dir "$OUTPUT_DIR/tianyi_broad" \
    --n-trials "$NARROW_TRIALS" \
    "${common_args[@]}"
