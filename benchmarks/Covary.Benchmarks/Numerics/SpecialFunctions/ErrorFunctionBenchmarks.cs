using BenchmarkDotNet.Attributes;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Benchmarks.Numerics.SpecialFunctions;

/// <summary>erfc below 1.25, at 1.25, where its method changes, and further out.</summary>
public class ErrorFunctionBenchmarks
{
    [Params(1, 1.25, 2, 5)]
    public double X { get; set; }

    [Benchmark]
    public double Erfc() => ErrorFunction.Erfc(X);
}
