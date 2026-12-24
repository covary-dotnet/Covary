using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.Signals;

/// <summary>The Fourier transform of a complex signal.</summary>
[BenchmarkCategory("Signals")]
public class FourierComparison : Comparison
{
    // small prime factors, a prime, and two powers of 2
    [Params(1_000, 1_009, 1_024, 65_536)]
    public int Points { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        Library.LoadSignal(Inputs.Signal(Points));
    }

    [Benchmark(Description = "Fourier transform")]
    public object Fourier() => Library.Fourier();
}
