# ML.NET Text Classification

> Classify text documents into categories using ML.NET's text featurization pipeline and classical machine learning trainers — no GPU required.

## Overview

### What is this?

A complete workflow for building text classification models in .NET using ML.NET. It takes raw text (sentences, documents, messages) and automatically learns to assign them to predefined categories. The entire NLP pipeline — from text normalization and tokenization to feature extraction and model training — runs on CPU without any GPU or Python dependencies.

### Why use this?

Text classification is one of the most common NLP tasks, but setting it up from scratch requires stitching together many components: text preprocessing, feature engineering, model training, evaluation, and deployment. This workflow packages all of those steps into a structured, configurable pipeline that produces a deployable model from a single command.

Without this workflow, you would need to manually implement text normalization, tokenization, stop word removal, TF-IDF computation, and classifier training — or depend on Python-based tools that don't integrate natively with .NET applications.

### When to use this?

Use this workflow when you have labeled text data and need to automatically categorize new text into predefined classes using .NET/C#.

**Example use cases:**

- **Sentiment analysis** — Classify customer reviews as positive or negative
- **Spam filtering** — Detect spam emails or messages
- **Topic categorization** — Route articles into Sports, Technology, Politics, etc.
- **Customer support routing** — Assign support tickets to the correct team
- **Intent detection** — Classify user queries by intent for chatbot routing
- **Document classification** — Tag legal documents, medical records, or reports by type

---

## Quick Start

### Prerequisites

- [.NET 8.0 SDK](https://dotnet.microsoft.com/download/dotnet/8.0) or later
- No GPU required — runs entirely on CPU

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-dotnet-machinelearning-text-classification.git
cd workflow-dotnet-machinelearning-text-classification
dotnet restore
```

### Basic Usage

```bash
# Run multiclass topic classification with sample data (auto-generated)
dotnet run --project src/TextClassification

# Run binary sentiment analysis
dotnet run --project src/TextClassification -- --mode binary

# Use a custom trainer
dotnet run --project src/TextClassification -- --trainer lbfgs

# Use the custom featurization pipeline with trigrams
dotnet run --project src/TextClassification -- --custom-features --ngram-length 3
```

Or use the shell scripts:

```bash
./scripts/train.sh                    # Multiclass with defaults
./scripts/train.sh --mode binary      # Binary sentiment analysis
./scripts/train.sh --trainer lbfgs    # LBFGS trainer
```

---

## Project Structure

```
workflow-dotnet-machinelearning-text-classification/
├── README.md
├── TextClassification.sln              # Solution file
├── .gitignore
│
├── config/
│   └── pipeline_config.json            # Default pipeline configuration
│
├── src/TextClassification/
│   ├── TextClassification.csproj       # Project with ML.NET dependencies
│   ├── Program.cs                      # Main entry point and CLI argument parsing
│   ├── appsettings.json                # Runtime configuration
│   │
│   ├── Data/
│   │   └── DataLoader.cs              # Dataset loading and train/test splitting
│   │
│   ├── Models/
│   │   ├── TextData.cs                # Input schemas (multiclass + binary)
│   │   ├── TextPrediction.cs          # Output schemas (predictions)
│   │   └── PipelineSettings.cs        # Configuration model
│   │
│   ├── Pipeline/
│   │   ├── TextFeaturizer.cs          # Text-to-features pipeline (default + custom)
│   │   ├── ClassifierBuilder.cs       # Classifier pipeline assembly
│   │   ├── ModelEvaluator.cs          # Metrics computation and reporting
│   │   └── ModelManager.cs            # Model save/load/predict
│   │
│   └── Utils/
│       └── SampleDataGenerator.cs     # Generates demo training data
│
├── scripts/
│   ├── train.sh                       # Build and train entry point
│   ├── predict.sh                     # Load model and predict
│   └── test.sh                        # Run unit tests
│
├── data/
│   └── sample/                        # Auto-generated sample datasets
│
└── tests/TextClassification.Tests/
    ├── TextClassification.Tests.csproj
    └── PipelineTests.cs               # Unit tests for pipeline components
```

**Why this structure?**

The project follows .NET solution conventions with a clear separation of concerns. The `src/` directory contains the application code organized by responsibility: `Data/` for loading, `Models/` for schemas, `Pipeline/` for the ML workflow steps, and `Utils/` for helpers. This mirrors the workflow's six execution steps and makes it easy to extend individual components (e.g., adding a new trainer or a different featurization strategy) without touching unrelated code.

---

## Configuration

Settings can be provided via `appsettings.json`, `config/pipeline_config.json`, or command-line arguments (which take precedence).

### Key Parameters

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `ClassificationMode` | `--mode` | `multiclass` | `multiclass` or `binary` |
| `Trainer` | `--trainer` | `sdca` | `sdca`, `lbfgs`, or `fasttree` (binary only) |
| `TrainDataPath` | `--train-data` | `data/sample/train.tsv` | Path to training data |
| `TestDataPath` | `--test-data` | *(empty)* | Path to test data (uses split if omitted) |
| `TestFraction` | `--test-fraction` | `0.2` | Train/test split ratio |
| `UseCustomFeaturization` | `--custom-features` | `false` | Use custom pipeline instead of FeaturizeText |
| `NgramLength` | `--ngram-length` | `2` | N-gram size for custom pipeline |
| `ModelPath` | `--model-path` | `model.zip` | Output path for trained model |
| `Separator` | `--separator` | `\t` (tab) | Column delimiter in data file |
| `Seed` | `--seed` | `42` | Random seed for reproducibility |

---

## Detailed Usage

### Workflow Steps

The workflow follows six sequential steps, matching the ML.NET text classification pattern:

1. **Load Text Dataset** — Read labeled text data (TSV/CSV) into an `IDataView`. If no file exists, sample data is auto-generated for demonstration.

2. **Build Text Featurization Pipeline** — Convert raw text to numeric feature vectors. Two modes:
   - **Default (FeaturizeText):** All-in-one transform combining normalization, tokenization, n-gram extraction, and TF-IDF with L2 normalization.
   - **Custom pipeline:** Fine-grained control over each step — text normalization, word tokenization, stop word removal, word n-grams + character trigrams.

3. **Append Classifier and Train** — Attach a classification trainer to the featurization pipeline and call `Fit()`:
   - **Multiclass:** `SdcaMaximumEntropy` or `LbfgsMaximumEntropy` with automatic `MapValueToKey`/`MapKeyToValue` for string labels.
   - **Binary:** `SdcaLogisticRegression`, `FastTree`, or `LbfgsLogisticRegression`.

4. **Evaluate Classification Quality** — Score the test set and report metrics:
   - Multiclass: micro/macro accuracy, log-loss, confusion matrix.
   - Binary: accuracy, AUC, F1 score, precision, recall.

5. **Iterate and Improve** — Adjust n-gram size, enable character features, try different trainers, or provide more training data.

6. **Save and Deploy** — Save the complete pipeline (transforms + model) to a `.zip` file. Load it later for inference via `PredictionEngine` — raw text goes in, predicted labels come out.

### Data Format

Training data should be a tab-separated (or comma-separated) file with a header row:

**Multiclass:**
```
Label	Text
Sports	The team won the championship game in overtime
Technology	New AI model achieves state-of-the-art results
Politics	The senate passed the infrastructure bill today
```

**Binary:**
```
Label	Text
True	This product is amazing and works perfectly
False	Terrible quality, completely unusable
```

### Using Your Own Data

```bash
# Multiclass with your data
dotnet run --project src/TextClassification -- \
    --train-data path/to/your/data.tsv \
    --mode multiclass \
    --trainer sdca

# Binary with CSV data
dotnet run --project src/TextClassification -- \
    --train-data path/to/reviews.csv \
    --separator , \
    --mode binary \
    --trainer fasttree
```

### Advanced: Custom Featurization

The custom pipeline provides finer control over text processing:

```bash
dotnet run --project src/TextClassification -- \
    --custom-features \
    --ngram-length 3 \
    --trainer lbfgs
```

This builds a pipeline that applies: text normalization (lowercase, remove punctuation) → word tokenization → English stop word removal → TF-IDF weighted word n-grams → character trigrams → feature concatenation.

---

## Development

### Running Tests

```bash
dotnet test
# or
./scripts/test.sh
```

### Building

```bash
dotnet build
dotnet build -c Release
```

---

## References

- [ML.NET Documentation](https://docs.microsoft.com/dotnet/machine-learning/)
- [ML.NET GitHub Repository](https://github.com/dotnet/machinelearning)
- [ML.NET Cookbook — Text Classification](https://github.com/dotnet/machinelearning/blob/main/docs/code/MlNetCookBook.md)
- [ML.NET API Reference — Text Transforms](https://docs.microsoft.com/dotnet/api/microsoft.ml.textcatalog)

---

## License

MIT
