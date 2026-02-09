using Microsoft.ML;
using Microsoft.ML.Data;

namespace TextClassification.Pipeline;

/// <summary>
/// Evaluates trained text classification models and reports metrics.
/// Supports both multiclass and binary classification evaluation.
/// </summary>
public static class ModelEvaluator
{
    /// <summary>
    /// Evaluates a multiclass classification model and prints metrics.
    /// Reports micro/macro accuracy, log-loss, and per-class metrics.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="model">The trained model.</param>
    /// <param name="testData">The test dataset.</param>
    /// <param name="labelColumnName">Name of the label column.</param>
    /// <returns>The multiclass classification metrics.</returns>
    public static MulticlassClassificationMetrics EvaluateMulticlass(
        MLContext mlContext,
        ITransformer model,
        IDataView testData,
        string labelColumnName = "Label")
    {
        var predictions = model.Transform(testData);
        var metrics = mlContext.MulticlassClassification.Evaluate(
            predictions,
            labelColumnName: labelColumnName);

        Console.WriteLine("=== Multiclass Classification Metrics ===");
        Console.WriteLine($"  Micro Accuracy:    {metrics.MicroAccuracy:F4}");
        Console.WriteLine($"  Macro Accuracy:    {metrics.MacroAccuracy:F4}");
        Console.WriteLine($"  Log-Loss:          {metrics.LogLoss:F4}");
        Console.WriteLine($"  Log-Loss Reduction:{metrics.LogLossReduction:F4}");
        Console.WriteLine();

        PrintConfusionMatrix(metrics.ConfusionMatrix);

        return metrics;
    }

    /// <summary>
    /// Evaluates a binary classification model and prints metrics.
    /// Reports accuracy, AUC, F1, precision, and recall.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="model">The trained model.</param>
    /// <param name="testData">The test dataset.</param>
    /// <param name="labelColumnName">Name of the label column.</param>
    /// <returns>The binary classification metrics.</returns>
    public static CalibratedBinaryClassificationMetrics EvaluateBinary(
        MLContext mlContext,
        ITransformer model,
        IDataView testData,
        string labelColumnName = "Label")
    {
        var predictions = model.Transform(testData);
        var metrics = mlContext.BinaryClassification.Evaluate(
            predictions,
            labelColumnName: labelColumnName);

        Console.WriteLine("=== Binary Classification Metrics ===");
        Console.WriteLine($"  Accuracy:          {metrics.Accuracy:F4}");
        Console.WriteLine($"  AUC:               {metrics.AreaUnderRocCurve:F4}");
        Console.WriteLine($"  F1 Score:          {metrics.F1Score:F4}");
        Console.WriteLine($"  Precision:         {metrics.PositivePrecision:F4}");
        Console.WriteLine($"  Recall:            {metrics.PositiveRecall:F4}");
        Console.WriteLine($"  Log-Loss:          {metrics.LogLoss:F4}");
        Console.WriteLine();

        return metrics;
    }

    /// <summary>
    /// Performs cross-validation on a multiclass classification pipeline.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="pipeline">The full classification pipeline (untrained).</param>
    /// <param name="data">The full dataset to cross-validate on.</param>
    /// <param name="numberOfFolds">Number of cross-validation folds.</param>
    /// <param name="labelColumnName">Name of the label column.</param>
    public static void CrossValidateMulticlass(
        MLContext mlContext,
        IEstimator<ITransformer> pipeline,
        IDataView data,
        int numberOfFolds = 5,
        string labelColumnName = "Label")
    {
        Console.WriteLine($"Running {numberOfFolds}-fold cross-validation...");

        var cvResults = mlContext.MulticlassClassification.CrossValidate(
            data,
            pipeline,
            numberOfFolds: numberOfFolds,
            labelColumnName: labelColumnName);

        var microAccuracies = cvResults.Select(r => r.Metrics.MicroAccuracy).ToArray();
        var macroAccuracies = cvResults.Select(r => r.Metrics.MacroAccuracy).ToArray();

        Console.WriteLine($"  Micro Accuracy: {microAccuracies.Average():F4} (+/- {StandardDeviation(microAccuracies):F4})");
        Console.WriteLine($"  Macro Accuracy: {macroAccuracies.Average():F4} (+/- {StandardDeviation(macroAccuracies):F4})");
        Console.WriteLine();
    }

    private static void PrintConfusionMatrix(ConfusionMatrix matrix)
    {
        Console.WriteLine("  Confusion Matrix:");

        var counts = matrix.Counts;
        for (int i = 0; i < counts.Count; i++)
        {
            var row = string.Join("  ", counts[i].Select(c => c.ToString("F0").PadLeft(6)));
            Console.WriteLine($"    [{row}]");
        }

        Console.WriteLine();
    }

    private static double StandardDeviation(double[] values)
    {
        double avg = values.Average();
        double sumOfSquares = values.Sum(v => (v - avg) * (v - avg));
        return Math.Sqrt(sumOfSquares / values.Length);
    }
}
