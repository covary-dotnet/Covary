using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using Complex = System.Numerics.Complex;

namespace Covary.Benchmarks.Numerics.Signals;

/// <summary>Lengths with small prime factors beside a prime, and one signal beside many of the same length.</summary>
[MemoryDiagnoser]
public class FourierTransformBenchmarks
{
    private const int Many = 100;

    private Vector<Complex>[] _signals = null!;

    // 2^3 * 5^3, 2^10, a prime and 2^5 * 5^5
    [Params(1000, 1024, 1009, 100_000)]
    public int Length { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(1);
        _signals = [.. Enumerable.Range(0, Many).Select(_ => Vector<Complex>.Create(
            Length, _ => new Complex(random.NextDouble() - 0.5, random.NextDouble() - 0.5)))];
    }

    [Benchmark(Baseline = true)]
    public Vector<Complex> OneSignal() => FourierTransform.Forward(_signals[0]);

    /// <summary>The time for each signal, which would be lower if the work for a length were kept.</summary>
    [Benchmark(OperationsPerInvoke = Many)]
    public Vector<Complex> ManySignals()
    {
        var last = _signals[0];
        foreach (var signal in _signals)
        {
            last = FourierTransform.Forward(signal);
        }

        return last;
    }
}
