#!/usr/bin/env bash
# Load a trained model and run predictions on sample text.
#
# Usage:
#   ./scripts/predict.sh
#   ./scripts/predict.sh --model-path path/to/model.zip --mode binary

set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f "model.zip" ] && [ $# -eq 0 ]; then
    echo "No model.zip found. Run ./scripts/train.sh first to train a model."
    exit 1
fi

echo "Running predictions..."
dotnet run --project src/TextClassification/TextClassification.csproj -c Release -- "$@"
