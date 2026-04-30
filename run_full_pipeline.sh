#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/runs}"
OUTPUT_DIR="$OUTPUT_ROOT/run_$TIMESTAMP"
PYTHON_BIN="${PYTHON_BIN:-python}"
HEATMAP_SEED="${HEATMAP_SEED:-1}"

mkdir -p "$OUTPUT_DIR"

echo "Output directory: $OUTPUT_DIR"
echo "[1/3] Running benchmark grid search, then training the full comparison"
"$PYTHON_BIN" main.py train --output-dir "$OUTPUT_DIR" --grid-search

echo "[2/3] Building summaries and bar plots"
"$PYTHON_BIN" main.py bars --run-summary-csv "$OUTPUT_DIR/run_summary.csv" --output-dir "$OUTPUT_DIR"

echo "[3/3] Building grouped heatmaps"
"$PYTHON_BIN" main.py heatmaps --run-summary-csv "$OUTPUT_DIR/run_summary.csv" --output-dir "$OUTPUT_DIR" --seed "$HEATMAP_SEED"

echo "Pipeline finished successfully"
echo "Results saved to: $OUTPUT_DIR"