#!/usr/bin/env bash
# Setup script for llm-response-similarity evaluation environment

set -euo pipefail

echo "==> Setting up LLM Response Similarity evaluation environment"

# Python version check
python3 --version | grep -q "3\.[89]\|3\.1[0-9]" || {
  echo "ERROR: Python 3.8+ required"
  exit 1
}

# Create virtualenv
if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment"
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "==> Installing dependencies"
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "==> Verifying core imports"
python3 -c "
import torch, transformers, sentence_transformers, bert_score, sklearn
print(f'  torch:                 {torch.__version__}')
print(f'  transformers:          {transformers.__version__}')
print(f'  sentence-transformers: {sentence_transformers.__version__}')
print(f'  scikit-learn:          {sklearn.__version__}')
"

echo ""
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Run evaluation:  python src/evaluate.py --responses_dir data --output results/metrics.json"
