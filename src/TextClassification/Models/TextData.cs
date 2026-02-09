using Microsoft.ML.Data;

namespace TextClassification.Models;

/// <summary>
/// Input schema for text classification. Maps to labeled text data
/// with a string label column and a text content column.
/// </summary>
public class TextData
{
    [LoadColumn(0)]
    public string Label { get; set; } = string.Empty;

    [LoadColumn(1)]
    public string Text { get; set; } = string.Empty;
}

/// <summary>
/// Input schema for binary text classification (e.g., sentiment analysis).
/// The label is a boolean indicating positive/negative.
/// </summary>
public class BinaryTextData
{
    [LoadColumn(0)]
    [ColumnName("Label")]
    public bool Sentiment { get; set; }

    [LoadColumn(1)]
    public string Text { get; set; } = string.Empty;
}
