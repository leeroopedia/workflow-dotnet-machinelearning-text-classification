using Microsoft.ML;
using TextClassification.Models;

namespace TextClassification.Pipeline;

/// <summary>
/// Handles saving, loading, and running inference with trained text classification models.
/// The saved model includes the full pipeline (text transforms + classifier), so raw
/// text can be fed directly without external preprocessing.
/// </summary>
public static class ModelManager
{
    /// <summary>
    /// Saves a trained model pipeline to a .zip file.
    /// The saved model includes all text transforms, so no external preprocessing is needed.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="model">The trained model pipeline.</param>
    /// <param name="dataSchema">Schema of the training data (used for serialization).</param>
    /// <param name="modelPath">Output file path for the model (.zip).</param>
    public static void SaveModel(
        MLContext mlContext,
        ITransformer model,
        DataViewSchema dataSchema,
        string modelPath)
    {
        var directory = Path.GetDirectoryName(modelPath);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        mlContext.Model.Save(model, dataSchema, modelPath);
        Console.WriteLine($"Model saved to: {Path.GetFullPath(modelPath)}");
    }

    /// <summary>
    /// Loads a previously saved model from a .zip file.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="modelPath">Path to the saved model file.</param>
    /// <returns>The loaded model transformer.</returns>
    public static ITransformer LoadModel(MLContext mlContext, string modelPath)
    {
        var model = mlContext.Model.Load(modelPath, out _);
        Console.WriteLine($"Model loaded from: {Path.GetFullPath(modelPath)}");
        return model;
    }

    /// <summary>
    /// Creates a prediction engine for single-example multiclass inference.
    /// Accepts raw text and returns the predicted category label with confidence scores.
    /// </summary>
    public static PredictionEngine<TextData, TextPrediction> CreateMulticlassPredictionEngine(
        MLContext mlContext,
        ITransformer model)
    {
        return mlContext.Model.CreatePredictionEngine<TextData, TextPrediction>(model);
    }

    /// <summary>
    /// Creates a prediction engine for single-example binary inference.
    /// Accepts raw text and returns a boolean prediction with probability.
    /// </summary>
    public static PredictionEngine<BinaryTextData, BinaryTextPrediction> CreateBinaryPredictionEngine(
        MLContext mlContext,
        ITransformer model)
    {
        return mlContext.Model.CreatePredictionEngine<BinaryTextData, BinaryTextPrediction>(model);
    }

    /// <summary>
    /// Runs multiclass prediction on a single text input and prints the result.
    /// </summary>
    public static TextPrediction PredictMulticlass(
        PredictionEngine<TextData, TextPrediction> engine,
        string text)
    {
        var input = new TextData { Text = text };
        var prediction = engine.Predict(input);

        Console.WriteLine($"Text:      \"{Truncate(text, 80)}\"");
        Console.WriteLine($"Predicted: {prediction.PredictedLabel}");

        if (prediction.Score.Length > 0)
        {
            var topScores = prediction.Score
                .Select((score, index) => (Score: score, Index: index))
                .OrderByDescending(x => x.Score)
                .Take(3);

            Console.WriteLine($"Top scores: {string.Join(", ", topScores.Select(s => $"[{s.Index}]={s.Score:F3}"))}");
        }

        Console.WriteLine();
        return prediction;
    }

    /// <summary>
    /// Runs binary prediction on a single text input and prints the result.
    /// </summary>
    public static BinaryTextPrediction PredictBinary(
        PredictionEngine<BinaryTextData, BinaryTextPrediction> engine,
        string text)
    {
        var input = new BinaryTextData { Text = text };
        var prediction = engine.Predict(input);

        Console.WriteLine($"Text:        \"{Truncate(text, 80)}\"");
        Console.WriteLine($"Predicted:   {(prediction.PredictedLabel ? "Positive" : "Negative")}");
        Console.WriteLine($"Probability: {prediction.Probability:F4}");
        Console.WriteLine();

        return prediction;
    }

    private static string Truncate(string text, int maxLength)
    {
        return text.Length <= maxLength ? text : text[..maxLength] + "...";
    }
}
