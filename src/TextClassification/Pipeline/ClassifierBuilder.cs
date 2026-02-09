using Microsoft.ML;

namespace TextClassification.Pipeline;

/// <summary>
/// Constructs complete classification pipelines by combining text featurization
/// with a classification trainer. Supports both multiclass and binary classification.
/// </summary>
public static class ClassifierBuilder
{
    /// <summary>
    /// Builds a multiclass classification pipeline. Applies MapValueToKey to the label column,
    /// appends the featurization and trainer, then maps predicted keys back to string labels.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="featurizer">The text featurization pipeline.</param>
    /// <param name="trainer">Trainer name: "sdca", "fasttree", or "lbfgs".</param>
    /// <param name="labelColumnName">Name of the label column.</param>
    /// <returns>A complete trainable pipeline.</returns>
    public static IEstimator<ITransformer> BuildMulticlassPipeline(
        MLContext mlContext,
        IEstimator<ITransformer> featurizer,
        string trainer = "sdca",
        string labelColumnName = "Label")
    {
        // Map string labels to numeric keys (required for multiclass trainers)
        var pipeline = mlContext.Transforms.Conversion.MapValueToKey(
                outputColumnName: labelColumnName,
                inputColumnName: labelColumnName)
            .Append(featurizer)
            .AppendCacheCheckpoint(mlContext);

        // Append the selected trainer
        var trainerEstimator = trainer.ToLowerInvariant() switch
        {
            "sdca" => pipeline.Append(
                mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                    labelColumnName: labelColumnName,
                    featureColumnName: "Features")),

            "lbfgs" => pipeline.Append(
                mlContext.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
                    labelColumnName: labelColumnName,
                    featureColumnName: "Features")),

            _ => throw new ArgumentException(
                $"Unsupported multiclass trainer: '{trainer}'. Use 'sdca' or 'lbfgs'.", nameof(trainer))
        };

        // Map predicted key back to original string label
        return trainerEstimator.Append(
            mlContext.Transforms.Conversion.MapKeyToValue(
                outputColumnName: "PredictedLabel"));
    }

    /// <summary>
    /// Builds a binary classification pipeline for two-class text classification
    /// (e.g., sentiment analysis, spam detection).
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="featurizer">The text featurization pipeline.</param>
    /// <param name="trainer">Trainer name: "sdca", "fasttree", or "lbfgs".</param>
    /// <param name="labelColumnName">Name of the label column.</param>
    /// <returns>A complete trainable pipeline.</returns>
    public static IEstimator<ITransformer> BuildBinaryPipeline(
        MLContext mlContext,
        IEstimator<ITransformer> featurizer,
        string trainer = "sdca",
        string labelColumnName = "Label")
    {
        var pipeline = featurizer.AppendCacheCheckpoint(mlContext);

        return trainer.ToLowerInvariant() switch
        {
            "sdca" => pipeline.Append(
                mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                    labelColumnName: labelColumnName,
                    featureColumnName: "Features")),

            "fasttree" => pipeline.Append(
                mlContext.BinaryClassification.Trainers.FastTree(
                    labelColumnName: labelColumnName,
                    featureColumnName: "Features")),

            "lbfgs" => pipeline.Append(
                mlContext.BinaryClassification.Trainers.LbfgsLogisticRegression(
                    labelColumnName: labelColumnName,
                    featureColumnName: "Features")),

            _ => throw new ArgumentException(
                $"Unsupported binary trainer: '{trainer}'. Use 'sdca', 'fasttree', or 'lbfgs'.", nameof(trainer))
        };
    }
}
