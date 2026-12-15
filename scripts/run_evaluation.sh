#!/usr/bin/env bash
# Run the full evaluation pipeline across all prefix lengths and models

set -euo pipefail

RESPONSES_DIR="${1:-data/responses}"
OUTPUT_DIR="${2:-results}"
PREFIX_LENGTHS="3 4 5"
N_CLUSTERS=10
LAMBDA=0.6

mkdir -p "$OUTPUT_DIR"

echo "==> LLM Response Similarity — Full Evaluation"
echo "    Responses : $RESPONSES_DIR"
echo "    Output    : $OUTPUT_DIR"
echo "    Prefixes  : $PREFIX_LENGTHS"
echo "    Clusters  : $N_CLUSTERS"
echo "    Lambda    : $LAMBDA"
echo ""

python3 src/evaluate.py \
  --responses_dir "$RESPONSES_DIR" \
  --output "$OUTPUT_DIR/metrics.json" \
  --prefix_lengths $PREFIX_LENGTHS \
  --n_clusters $N_CLUSTERS \
  --lam $LAMBDA

echo ""
echo "==> Done. Results written to $OUTPUT_DIR/metrics.json"
