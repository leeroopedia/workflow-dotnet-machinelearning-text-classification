using Microsoft.Extensions.Configuration;
using Microsoft.ML;
using TextClassification.Data;
using TextClassification.Models;
using TextClassification.Pipeline;
using TextClassification.Utils;

// ──────────────────────────────────────────────────────────
// ML.NET Text Classification Workflow
//
// Usage:
//   dotnet run                                    # Run with defaults (generates sample data)
//   dotnet run -- --train-data path/to/train.tsv  # Use custom training data
//   dotnet run -- --mode binary                   # Binary classification (sentiment)
//   dotnet run -- --trainer lbfgs --custom-features
//   dotnet run -- --help
// ──────────────────────────────────────────────────────────

var settings = ParseArguments(args);

Console.WriteLine("╔══════════════════════════════════════════╗");
Console.WriteLine("║   ML.NET Text Classification Workflow    ║");
Console.WriteLine("╚══════════════════════════════════════════╝");
Console.WriteLine();

// Step 1: Initialize MLContext
Console.WriteLine("[Step 1/6] Initializing ML.NET context...");
var mlContext = new MLContext(seed: settings.Seed);

// Step 2: Load and prepare data
Console.WriteLine("[Step 2/6] Loading text dataset...");
IDataView trainData;
IDataView testData;

if (settings.ClassificationMode == "binary")
{
    // Generate sample data if the specified file does not exist
    if (!File.Exists(settings.TrainDataPath))
    {
        Console.WriteLine("  Training data not found. Generating sample binary dataset...");
        SampleDataGenerator.GenerateBinarySample(settings.TrainDataPath);
    }

    var allData = DataLoader.LoadBinaryData(mlContext, settings.TrainDataPath, settings.Separator, settings.HasHeader);
    DataLoader.PreviewData(allData);

    if (!string.IsNullOrEmpty(settings.TestDataPath) && File.Exists(settings.TestDataPath))
    {
        trainData = allData;
        testData = DataLoader.LoadBinaryData(mlContext, settings.TestDataPath, settings.Separator, settings.HasHeader);
    }
    else
    {
        var split = DataLoader.SplitData(mlContext, allData, settings.TestFraction, settings.Seed);
        trainData = split.TrainSet;
        testData = split.TestSet;
    }
}
else
{
    // Generate sample data if the specified file does not exist
    if (!File.Exists(settings.TrainDataPath))
    {
        Console.WriteLine("  Training data not found. Generating sample multiclass dataset...");
        SampleDataGenerator.GenerateMulticlassSample(settings.TrainDataPath);
    }

    var allData = DataLoader.LoadMulticlassData(mlContext, settings.TrainDataPath, settings.Separator, settings.HasHeader);
    DataLoader.PreviewData(allData);

    if (!string.IsNullOrEmpty(settings.TestDataPath) && File.Exists(settings.TestDataPath))
    {
        trainData = allData;
        testData = DataLoader.LoadMulticlassData(mlContext, settings.TestDataPath, settings.Separator, settings.HasHeader);
    }
    else
    {
        var split = DataLoader.SplitData(mlContext, allData, settings.TestFraction, settings.Seed);
        trainData = split.TrainSet;
        testData = split.TestSet;
    }
}

Console.WriteLine();

// Step 3: Build text featurization pipeline
Console.WriteLine("[Step 3/6] Building text featurization pipeline...");
IEstimator<ITransformer> featurizer;

if (settings.UseCustomFeaturization)
{
    Console.WriteLine("  Using custom pipeline: NormalizeText → TokenizeWords → RemoveStopWords → N-grams + CharTrigrams");
    featurizer = TextFeaturizer.BuildCustomPipeline(
        mlContext,
        ngramLength: settings.NgramLength,
        useAllLengths: settings.UseAllNgramLengths);
}
else
{
    Console.WriteLine("  Using FeaturizeText (all-in-one text featurization)");
    featurizer = TextFeaturizer.BuildDefaultPipeline(mlContext);
}

// Step 4: Append classifier and train
Console.WriteLine($"[Step 4/6] Training {settings.ClassificationMode} classifier ({settings.Trainer})...");
ITransformer model;
DataViewSchema dataSchema;

if (settings.ClassificationMode == "binary")
{
    var pipeline = ClassifierBuilder.BuildBinaryPipeline(mlContext, featurizer, settings.Trainer);
    model = pipeline.Fit(trainData);
    dataSchema = trainData.Schema;
}
else
{
    var pipeline = ClassifierBuilder.BuildMulticlassPipeline(mlContext, featurizer, settings.Trainer);
    model = pipeline.Fit(trainData);
    dataSchema = trainData.Schema;
}

Console.WriteLine("  Training complete.");
Console.WriteLine();

// Step 5: Evaluate model quality
Console.WriteLine("[Step 5/6] Evaluating classification quality...");
if (settings.ClassificationMode == "binary")
{
    ModelEvaluator.EvaluateBinary(mlContext, model, testData);
}
else
{
    ModelEvaluator.EvaluateMulticlass(mlContext, model, testData);
}

// Step 6: Save model and run sample predictions
Console.WriteLine("[Step 6/6] Saving model and running sample predictions...");
ModelManager.SaveModel(mlContext, model, dataSchema, settings.ModelPath);
Console.WriteLine();

// Run sample predictions
Console.WriteLine("── Sample Predictions ──");
if (settings.ClassificationMode == "binary")
{
    var engine = ModelManager.CreateBinaryPredictionEngine(mlContext, model);
    ModelManager.PredictBinary(engine, "This product is amazing and works perfectly");
    ModelManager.PredictBinary(engine, "Terrible quality, broke after one day");
    ModelManager.PredictBinary(engine, "The delivery was fast and the packaging was good");
}
else
{
    var engine = ModelManager.CreateMulticlassPredictionEngine(mlContext, model);
    ModelManager.PredictMulticlass(engine, "The team scored a winning goal in the final minutes");
    ModelManager.PredictMulticlass(engine, "New AI model achieves state-of-the-art performance");
    ModelManager.PredictMulticlass(engine, "The senator proposed a new education funding bill");
    ModelManager.PredictMulticlass(engine, "The movie received rave reviews from critics worldwide");
}

Console.WriteLine("Workflow completed successfully.");


// ── Argument Parsing ──

static PipelineSettings ParseArguments(string[] args)
{
    var settings = new PipelineSettings();

    // Load from appsettings.json if present
    var configPath = Path.Combine(AppContext.BaseDirectory, "appsettings.json");
    if (File.Exists(configPath))
    {
        var config = new ConfigurationBuilder()
            .AddJsonFile(configPath, optional: true)
            .Build();

        config.GetSection("Pipeline").Bind(settings);
    }

    // Override with command-line arguments
    for (int i = 0; i < args.Length; i++)
    {
        switch (args[i].ToLowerInvariant())
        {
            case "--help" or "-h":
                PrintHelp();
                Environment.Exit(0);
                break;
            case "--train-data":
                settings.TrainDataPath = args[++i];
                break;
            case "--test-data":
                settings.TestDataPath = args[++i];
                break;
            case "--test-fraction":
                settings.TestFraction = double.Parse(args[++i]);
                break;
            case "--separator":
                settings.Separator = args[++i][0];
                break;
            case "--model-path":
                settings.ModelPath = args[++i];
                break;
            case "--mode":
                settings.ClassificationMode = args[++i].ToLowerInvariant();
                break;
            case "--trainer":
                settings.Trainer = args[++i].ToLowerInvariant();
                break;
            case "--custom-features":
                settings.UseCustomFeaturization = true;
                break;
            case "--ngram-length":
                settings.NgramLength = int.Parse(args[++i]);
                break;
            case "--seed":
                settings.Seed = int.Parse(args[++i]);
                break;
        }
    }

    Console.WriteLine($"Configuration:");
    Console.WriteLine($"  Mode:           {settings.ClassificationMode}");
    Console.WriteLine($"  Trainer:        {settings.Trainer}");
    Console.WriteLine($"  Train data:     {settings.TrainDataPath}");
    Console.WriteLine($"  Featurization:  {(settings.UseCustomFeaturization ? "Custom pipeline" : "FeaturizeText")}");
    Console.WriteLine($"  Model output:   {settings.ModelPath}");
    Console.WriteLine();

    return settings;
}

static void PrintHelp()
{
    Console.WriteLine(@"
ML.NET Text Classification Workflow

USAGE:
    dotnet run [OPTIONS]

OPTIONS:
    --train-data <path>       Path to training data (TSV/CSV)
    --test-data <path>        Path to test data (optional; uses split if omitted)
    --test-fraction <0.0-1.0> Fraction for train/test split (default: 0.2)
    --separator <char>        Column separator (default: tab)
    --model-path <path>       Output path for trained model (default: model.zip)
    --mode <multiclass|binary> Classification mode (default: multiclass)
    --trainer <sdca|lbfgs|fasttree> Trainer algorithm (default: sdca)
    --custom-features         Use custom featurization pipeline instead of FeaturizeText
    --ngram-length <int>      N-gram length for custom pipeline (default: 2)
    --seed <int>              Random seed for reproducibility (default: 42)
    -h, --help                Show this help message

EXAMPLES:
    # Multiclass topic classification with sample data
    dotnet run

    # Binary sentiment analysis
    dotnet run -- --mode binary

    # Custom data with LBFGS trainer
    dotnet run -- --train-data mydata.tsv --trainer lbfgs

    # Custom featurization with trigrams
    dotnet run -- --custom-features --ngram-length 3
");
}
