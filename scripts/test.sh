#!/usr/bin/env bash
# Run unit tests for the text classification project.
#
# Usage:
#   ./scripts/test.sh

set -euo pipefail
cd "$(dirname "$0")/.."

echo "Running tests..."
dotnet test tests/TextClassification.Tests/TextClassification.Tests.csproj --nologo -v normal
