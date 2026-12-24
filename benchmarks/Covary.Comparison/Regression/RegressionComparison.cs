using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.Regression;

/// <summary>A linear regression with 5 inputs, by least squares.</summary>
[BenchmarkCategory("Regression")]
public class RegressionComparison : Comparison
{
    public const int InputCount = 5;

    [Params(1_000, 100_000)]
    public int Points { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var (x, y) = Inputs.Points(Points, InputCount);
        Library.Configure();
        Library.LoadPoints(x, y);
    }

    [Benchmark(Description = "Linear regression, 5 inputs")]
    public object Regression() => Library.Regression();
}
