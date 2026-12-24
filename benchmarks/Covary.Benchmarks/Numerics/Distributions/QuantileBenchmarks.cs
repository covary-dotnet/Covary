using BenchmarkDotNet.Attributes;
using Covary.Numerics.Distributions;

namespace Covary.Benchmarks.Numerics.Distributions;

/// <summary>Quantiles that have to be searched for: far out in the lower tail, near the middle, and at 97.5%.</summary>
public class QuantileBenchmarks
{
    private readonly StudentT _studentT = new(10);
    private readonly Gamma _gamma = new(shape: 3, rate: 2);
    private readonly Beta _beta = new(8, 4);
    private readonly FisherF _fisherF = new(3, 16);

    [Params(1e-10, 0.3, 0.975)]
    public double Probability { get; set; }

    [Benchmark]
    public double StudentT() => _studentT.Quantile(Probability);

    [Benchmark]
    public double Gamma() => _gamma.Quantile(Probability);

    [Benchmark]
    public double Beta() => _beta.Quantile(Probability);

    [Benchmark]
    public double FisherF() => _fisherF.Quantile(Probability);
}
