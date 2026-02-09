using Microsoft.ML;
using Microsoft.ML.Data;
using TextClassification.Models;

namespace TextClassification.Data;

/// <summary>
/// Handles loading text datasets into IDataView and splitting into train/test sets.
/// Supports both TSV/CSV files with configurable schema mapping.
/// </summary>
public static class DataLoader
{
    /// <summary>
    /// Loads a labeled text dataset from a delimited file for multiclass classification.
    /// Expected format: Label{separator}Text
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="path">Path to the data file.</param>
    /// <param name="separator">Column delimiter character.</param>
    /// <param name="hasHeader">Whether the file has a header row.</param>
    /// <returns>An IDataView containing the loaded data.</returns>
    public static IDataView LoadMulticlassData(
        MLContext mlContext,
        string path,
        char separator = '\t',
        bool hasHeader = true)
    {
        return mlContext.Data.LoadFromTextFile<TextData>(
            path: path,
            separatorChar: separator,
            hasHeader: hasHeader,
            allowQuoting: true);
    }

    /// <summary>
    /// Loads a labeled text dataset from a delimited file for binary classification.
    /// Expected format: Label(bool){separator}Text
    /// </summary>
    public static IDataView LoadBinaryData(
        MLContext mlContext,
        string path,
        char separator = '\t',
        bool hasHeader = true)
    {
        return mlContext.Data.LoadFromTextFile<BinaryTextData>(
            path: path,
            separatorChar: separator,
            hasHeader: hasHeader,
            allowQuoting: true);
    }

    /// <summary>
    /// Splits a dataset into training and test sets.
    /// </summary>
    /// <param name="mlContext">The ML.NET context.</param>
    /// <param name="data">The full dataset to split.</param>
    /// <param name="testFraction">Fraction of data to use for testing (0.0 - 1.0).</param>
    /// <param name="seed">Random seed for reproducible splits.</param>
    /// <returns>A TrainTestData struct with TrainSet and TestSet properties.</returns>
    public static DataOperationsCatalog.TrainTestData SplitData(
        MLContext mlContext,
        IDataView data,
        double testFraction = 0.2,
        int? seed = 42)
    {
        return mlContext.Data.TrainTestSplit(data, testFraction: testFraction, seed: seed);
    }

    /// <summary>
    /// Previews the first N rows of a dataset for inspection.
    /// </summary>
    public static void PreviewData(IDataView data, int maxRows = 5)
    {
        var preview = data.Preview(maxRows: maxRows);

        Console.WriteLine($"Schema: {string.Join(", ", data.Schema.Select(c => $"{c.Name}:{c.Type}"))}");
        Console.WriteLine($"Preview ({preview.RowView.Length} rows):");

        foreach (var row in preview.RowView)
        {
            var values = string.Join(" | ", row.Values.Select(v => $"{v.Key}={Truncate(v.Value?.ToString(), 60)}"));
            Console.WriteLine($"  {values}");
        }
    }

    private static string Truncate(string? value, int maxLength)
    {
        if (string.IsNullOrEmpty(value)) return "(null)";
        return value.Length <= maxLength ? value : value[..maxLength] + "...";
    }
}
