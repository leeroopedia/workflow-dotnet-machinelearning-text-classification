using Microsoft.ML;
using TextClassification.Data;
using TextClassification.Models;
using TextClassification.Pipeline;
using TextClassification.Utils;
using Xunit;

namespace TextClassification.Tests;

public class PipelineTests : IDisposable
{
    private readonly string _tempDir;

    public PipelineTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"mlnet_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
        {
            Directory.Delete(_tempDir, recursive: true);
        }
    }

    [Fact]
    public void SampleDataGenerator_CreatesMulticlassFile()
    {
        var path = Path.Combine(_tempDir, "multi.tsv");
        SampleDataGenerator.GenerateMulticlassSample(path);

        Assert.True(File.Exists(path));
        var lines = File.ReadAllLines(path);
        Assert.True(lines.Length > 1, "Should have header + data rows");
        Assert.Equal("Label\tText", lines[0]);
    }

    [Fact]
    public void SampleDataGenerator_CreatesBinaryFile()
    {
        var path = Path.Combine(_tempDir, "binary.tsv");
        SampleDataGenerator.GenerateBinarySample(path);

        Assert.True(File.Exists(path));
        var lines = File.ReadAllLines(path);
        Assert.True(lines.Length > 1, "Should have header + data rows");
    }

    [Fact]
    public void DataLoader_LoadsMulticlassData()
    {
        var path = Path.Combine(_tempDir, "multi.tsv");
        SampleDataGenerator.GenerateMulticlassSample(path);

        var mlContext = new MLContext(seed: 42);
        var data = DataLoader.LoadMulticlassData(mlContext, path);

        Assert.NotNull(data);
        Assert.Contains(data.Schema, col => col.Name == "Label");
        Assert.Contains(data.Schema, col => col.Name == "Text");
    }

    [Fact]
    public void DataLoader_SplitsData()
    {
        var path = Path.Combine(_tempDir, "multi.tsv");
        SampleDataGenerator.GenerateMulticlassSample(path);

        var mlContext = new MLContext(seed: 42);
        var data = DataLoader.LoadMulticlassData(mlContext, path);
        var split = DataLoader.SplitData(mlContext, data, testFraction: 0.3);

        Assert.NotNull(split.TrainSet);
        Assert.NotNull(split.TestSet);
    }

    [Fact]
    public void DefaultFeaturizer_ProducesFeatures()
    {
        var path = Path.Combine(_tempDir, "multi.tsv");
        SampleDataGenerator.GenerateMulticlassSample(path);

        var mlContext = new MLContext(seed: 42);
        var data = DataLoader.LoadMulticlassData(mlContext, path);

        var pipeline = TextFeaturizer.BuildDefaultPipeline(mlContext);
        var transformer = pipeline.Fit(data);
        var transformed = transformer.Transform(data);

        Assert.Contains(transformed.Schema, col => col.Name == "Features");
    }

    [Fact]
    public void MulticlassPipeline_TrainsAndPredicts()
    {
        var path = Path.Combine(_tempDir, "multi.tsv");
        SampleDataGenerator.GenerateMulticlassSample(path);

        var mlContext = new MLContext(seed: 42);
        var data = DataLoader.LoadMulticlassData(mlContext, path);

        var featurizer = TextFeaturizer.BuildDefaultPipeline(mlContext);
        var pipeline = ClassifierBuilder.BuildMulticlassPipeline(mlContext, featurizer, "sdca");

        var model = pipeline.Fit(data);
        var engine = ModelManager.CreateMulticlassPredictionEngine(mlContext, model);
        var prediction = engine.Predict(new TextData { Text = "The team won the big game" });

        Assert.False(string.IsNullOrEmpty(prediction.PredictedLabel));
        Assert.NotEmpty(prediction.Score);
    }

    [Fact]
    public void ModelManager_SavesAndLoadsModel()
    {
        var dataPath = Path.Combine(_tempDir, "multi.tsv");
        var modelPath = Path.Combine(_tempDir, "model.zip");
        SampleDataGenerator.GenerateMulticlassSample(dataPath);

        var mlContext = new MLContext(seed: 42);
        var data = DataLoader.LoadMulticlassData(mlContext, dataPath);

        var featurizer = TextFeaturizer.BuildDefaultPipeline(mlContext);
        var pipeline = ClassifierBuilder.BuildMulticlassPipeline(mlContext, featurizer, "sdca");
        var model = pipeline.Fit(data);

        ModelManager.SaveModel(mlContext, model, data.Schema, modelPath);
        Assert.True(File.Exists(modelPath));

        var loadedModel = ModelManager.LoadModel(mlContext, modelPath);
        Assert.NotNull(loadedModel);

        var engine = ModelManager.CreateMulticlassPredictionEngine(mlContext, loadedModel);
        var prediction = engine.Predict(new TextData { Text = "New smartphone released" });
        Assert.False(string.IsNullOrEmpty(prediction.PredictedLabel));
    }
}
