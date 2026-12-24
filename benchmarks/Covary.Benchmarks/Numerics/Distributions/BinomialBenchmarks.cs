using BenchmarkDotNet.Attributes;
using Covary.Numerics.Distributions;

namespace Covary.Benchmarks.Numerics.Distributions;

/// <summary>
/// Probabilities and a quantile for 10 to a million trials, which must not take a step for each trial.
/// </summary>
public class BinomialBenchmarks
{
    private Binomial _binomial = null!;
    private int _threeDeviationsUp;

    [Params(10, 1000, 1_000_000)]
    public int Trials { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        _binomial = new Binomial(Trials, 0.3);
        _threeDeviationsUp = (int)(_binomial.Mean + 3 * _binomial.StandardDeviation);
    }

    [Benchmark]
    public double CumulativeProbability() => _binomial.CumulativeProbability((int)_binomial.Mean);

    [Benchmark]
    public double ProbabilityAbove() => _binomial.ProbabilityAbove(_threeDeviationsUp);

    [Benchmark]
    public int Quantile() => _binomial.Quantile(0.975);
}
