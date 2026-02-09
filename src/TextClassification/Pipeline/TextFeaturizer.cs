using Microsoft.ML;
using Microsoft.ML.Transforms.Text;

namespace TextClassification.Pipeline;

/// <summary>
/// Builds text featurization pipelines that convert raw text into numeric feature vectors.
/// Supports both a one-line FeaturizeText approach and a custom multi-step pipeline.
/// </summary>
public static class TextFeaturizer
{
    /// <summary>
    /// Creates a text featurization pipeline using the all-in-one FeaturizeText transform.
    /// This combines text normalization, tokenization, n-gram extraction, and TF-IDF weighting
    /// into a single operation with L2 normalization.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="outputColumnName">Name of the output feature column.</param>
    /// <param name="inputColumnName">Name of the input text column.</param>
    /// <returns>An estimator that converts text to a numeric feature vector.</returns>
    public static IEstimator<ITransformer> BuildDefaultPipeline(
        MLContext mlContext,
        string outputColumnName = "Features",
        string inputColumnName = "Text")
    {
        return mlContext.Transforms.Text.FeaturizeText(
            outputColumnName: outputColumnName,
            inputColumnName: inputColumnName);
    }

    /// <summary>
    /// Creates a custom text featurization pipeline with fine-grained control over each step:
    /// 1. Text normalization (lowercase, remove punctuation)
    /// 2. Word tokenization
    /// 3. Stop word removal
    /// 4. N-gram extraction with TF-IDF weighting
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="ngramLength">Maximum n-gram length (default: 2 for bigrams).</param>
    /// <param name="useAllLengths">Include all n-gram lengths up to ngramLength.</param>
    /// <param name="inputColumnName">Name of the input text column.</param>
    /// <returns>An estimator pipeline that converts text to a numeric feature vector.</returns>
    public static IEstimator<ITransformer> BuildCustomPipeline(
        MLContext mlContext,
        int ngramLength = 2,
        bool useAllLengths = true,
        string inputColumnName = "Text")
    {
        // Step 1: Normalize text - lowercase, remove diacritics and punctuation
        var pipeline = mlContext.Transforms.Text.NormalizeText(
                outputColumnName: "NormalizedText",
                inputColumnName: inputColumnName,
                caseMode: TextNormalizingEstimator.CaseMode.Lower,
                keepDiacritics: false,
                keepPunctuations: false,
                keepNumbers: true)

            // Step 2: Tokenize into individual words
            .Append(mlContext.Transforms.Text.TokenizeIntoWords(
                outputColumnName: "Tokens",
                inputColumnName: "NormalizedText"))

            // Step 3: Remove common English stop words
            .Append(mlContext.Transforms.Text.RemoveDefaultStopWords(
                outputColumnName: "FilteredTokens",
                inputColumnName: "Tokens",
                language: StopWordsRemovingEstimator.Language.English))

            // Step 4: Extract word n-grams with TF-IDF weighting
            .Append(mlContext.Transforms.Conversion.MapValueToKey(
                outputColumnName: "FilteredTokenKeys",
                inputColumnName: "FilteredTokens"))
            .Append(mlContext.Transforms.Text.ProduceNgrams(
                outputColumnName: "NgramFeatures",
                inputColumnName: "FilteredTokenKeys",
                ngramLength: ngramLength,
                useAllLengths: useAllLengths,
                weighting: NgramExtractingEstimator.WeightingCriteria.TfIdf))

            // Step 5: Also produce character trigram features for misspelling robustness
            .Append(mlContext.Transforms.Text.TokenizeIntoCharactersAsKeys(
                outputColumnName: "TextChars",
                inputColumnName: "NormalizedText"))
            .Append(mlContext.Transforms.Text.ProduceNgrams(
                outputColumnName: "CharNgramFeatures",
                inputColumnName: "TextChars",
                ngramLength: 3,
                useAllLengths: false,
                weighting: NgramExtractingEstimator.WeightingCriteria.TfIdf))

            // Step 6: Concatenate all feature vectors into a single Features column
            .Append(mlContext.Transforms.Concatenate(
                outputColumnName: "Features",
                "NgramFeatures", "CharNgramFeatures"));

        return pipeline;
    }
}
