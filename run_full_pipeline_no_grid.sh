#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/runs}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/run_$TIMESTAMP}"
PYTHON_BIN="${PYTHON_BIN:-python}"
HEATMAP_SEED="${HEATMAP_SEED:-1}"
DEVICE="${DEVICE:-cuda}"
TRAIN_TOTAL_AGENT_STEPS="${TRAIN_TOTAL_AGENT_STEPS:-}"
TRAIN_METHODS="${TRAIN_METHODS:-}"
TRAIN_SEEDS="${TRAIN_SEEDS:-}"
TRAIN_CHECKPOINT_INTERVAL="${TRAIN_CHECKPOINT_INTERVAL:-}"
TRAIN_ALLOW_RESUME="${TRAIN_ALLOW_RESUME:-1}"

TRAIN_ARGS=(
	--output-dir "$OUTPUT_DIR"
	--device "$DEVICE"
	--games Enduro Atlantis RoadRunner
	--game-devices cuda:0 cuda:1 cuda:2
)

if [[ -n "$TRAIN_TOTAL_AGENT_STEPS" ]]; then
	TRAIN_ARGS+=(--total-agent-steps "$TRAIN_TOTAL_AGENT_STEPS")
fi

if [[ -n "$TRAIN_METHODS" ]]; then
	# shellcheck disable=SC2206
	METHODS_ARRAY=($TRAIN_METHODS)
	TRAIN_ARGS+=(--methods "${METHODS_ARRAY[@]}")
fi

if [[ -n "$TRAIN_SEEDS" ]]; then
	# shellcheck disable=SC2206
	SEEDS_ARRAY=($TRAIN_SEEDS)
	TRAIN_ARGS+=(--seeds "${SEEDS_ARRAY[@]}")
fi

if [[ -n "$TRAIN_CHECKPOINT_INTERVAL" ]]; then
	TRAIN_ARGS+=(--checkpoint-interval "$TRAIN_CHECKPOINT_INTERVAL")
fi

if [[ "$TRAIN_ALLOW_RESUME" == "0" ]]; then
	TRAIN_ARGS+=(--no-resume)
else
	TRAIN_ARGS+=(--resume)
fi

mkdir -p "$OUTPUT_DIR"

echo "Output directory: $OUTPUT_DIR"
echo "[1/3] Running full training without grid search"
"$PYTHON_BIN" main.py train "${TRAIN_ARGS[@]}"

echo "[2/3] Building summaries and bar plots"
"$PYTHON_BIN" main.py bars --run-summary-csv "$OUTPUT_DIR/run_summary.csv" --output-dir "$OUTPUT_DIR"

echo "[3/3] Building grouped heatmaps"
"$PYTHON_BIN" main.py heatmaps --run-summary-csv "$OUTPUT_DIR/run_summary.csv" --output-dir "$OUTPUT_DIR" --seed "$HEATMAP_SEED" --device "$DEVICE"

echo "Pipeline finished successfully"
echo "Results saved to: $OUTPUT_DIR"