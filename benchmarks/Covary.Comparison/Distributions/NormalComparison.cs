using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.Distributions;

/// <summary>Drawing from a normal distribution, and its cumulative probabilities.</summary>
[BenchmarkCategory("Distributions")]
public class NormalComparison : Comparison
{
    private double[] _z = null!;

    [Params(100_000)]
    public int Values { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        _z = Inputs.Values(Values, -6, 6);
    }

    [Benchmark(Description = "Normal samples")]
    public double[] Samples() => Library.NormalSamples(Values);

    [Benchmark(Description = "Normal cumulative probabilities")]
    public double[] Probabilities() => Library.NormalProbabilities(_z);
}
