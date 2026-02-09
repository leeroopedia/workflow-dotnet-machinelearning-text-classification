using Microsoft.ML.Data;

namespace TextClassification.Models;

/// <summary>
/// Output schema for multiclass text classification predictions.
/// Contains the predicted category label and per-class confidence scores.
/// </summary>
public class TextPrediction
{
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = string.Empty;

    public float[] Score { get; set; } = Array.Empty<float>();
}

/// <summary>
/// Output schema for binary text classification predictions.
/// Contains the predicted label, probability, and raw score.
/// </summary>
public class BinaryTextPrediction
{
    [ColumnName("PredictedLabel")]
    public bool PredictedLabel { get; set; }

    public float Probability { get; set; }

    public float Score { get; set; }
}
