#!/usr/bin/env bash
# Train a text classification model using ML.NET.
#
# Usage:
#   ./scripts/train.sh                          # Multiclass with defaults
#   ./scripts/train.sh --mode binary            # Binary sentiment analysis
#   ./scripts/train.sh --trainer lbfgs          # Use LBFGS trainer
#   ./scripts/train.sh --custom-features        # Custom featurization pipeline

set -euo pipefail
cd "$(dirname "$0")/.."

echo "Building project..."
dotnet build src/TextClassification/TextClassification.csproj -c Release --nologo -v q

echo ""
echo "Running text classification workflow..."
dotnet run --project src/TextClassification/TextClassification.csproj -c Release --no-build -- "$@"
