namespace TextClassification.Models;

/// <summary>
/// Configuration model for the text classification pipeline.
/// Bound from appsettings.json or command-line arguments.
/// </summary>
public class PipelineSettings
{
    /// <summary>Path to the training data file (TSV or CSV).</summary>
    public string TrainDataPath { get; set; } = "data/sample/train.tsv";

    /// <summary>Path to the test data file. If empty, uses train-test split.</summary>
    public string TestDataPath { get; set; } = "";

    /// <summary>Fraction of data to hold out for testing when no separate test file is provided.</summary>
    public double TestFraction { get; set; } = 0.2;

    /// <summary>Column separator character in the data file.</summary>
    public char Separator { get; set; } = '\t';

    /// <summary>Whether the data file has a header row.</summary>
    public bool HasHeader { get; set; } = true;

    /// <summary>Path to save the trained model (.zip).</summary>
    public string ModelPath { get; set; } = "model.zip";

    /// <summary>Classification mode: "multiclass" or "binary".</summary>
    public string ClassificationMode { get; set; } = "multiclass";

    /// <summary>Trainer to use: "sdca", "fasttree", or "lbfgs".</summary>
    public string Trainer { get; set; } = "sdca";

    /// <summary>Whether to use the all-in-one FeaturizeText or a custom pipeline.</summary>
    public bool UseCustomFeaturization { get; set; } = false;

    /// <summary>N-gram length for custom featurization pipeline.</summary>
    public int NgramLength { get; set; } = 2;

    /// <summary>Whether to include all n-gram lengths up to NgramLength.</summary>
    public bool UseAllNgramLengths { get; set; } = true;

    /// <summary>Random seed for reproducibility.</summary>
    public int? Seed { get; set; } = 42;
}
