using BenchmarkDotNet.Attributes;
using Covary.Numerics.Distributions;

namespace Covary.Benchmarks.Numerics.Distributions;

/// <summary>Drawing a normal value, alone and as one of many in a call.</summary>
public class SamplingBenchmarks
{
    private const int Count = 10_000;

    private readonly Normal _normal = Normal.FromStandardDeviation(3, 2);
    private readonly Random _random = new(1);

    [Benchmark]
    public double NormalOnce() => _normal.Sample(_random);

    [Benchmark(OperationsPerInvoke = Count)]
    public double[] NormalMany() => _normal.Sample(_random, Count);
}
