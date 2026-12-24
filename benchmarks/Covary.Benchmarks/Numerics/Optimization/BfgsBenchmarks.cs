using BenchmarkDotNet.Attributes;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Benchmarks.Numerics.Optimization;

/// <summary>A whole search along the curved valley of Rosenbrock's function, for 2 to 100 inputs.</summary>
[MemoryDiagnoser]
public class BfgsBenchmarks
{
    private readonly Bfgs<double> _bfgs = new(1e-6, 1000);
    private Vector<double> _start = null!;

    [Params(2, 10, 50, 100)]
    public int Inputs { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        _start = Vector<double>.Create(Inputs, i => i % 2 == 0 ? -1.2 : 1);

        if (Minimize().Reason != TerminationReason.Converged)
            throw new InvalidOperationException("Expected the search to converge");
    }

    [Benchmark]
    public OptimizationResult<double> Minimize() => _bfgs.Minimize(Rosenbrock, _start);

    /// <summary>A curved valley in many dimensions: sum_i(100 * (x_{i+1} - x_i^2)^2 + (1 - x_i)^2).</summary>
    private static Evaluation<double> Rosenbrock(Vector<double> x)
    {
        var value = 0.0;
        var gradient = new Vector<double>(x.Length);
        for (var i = 0; i < x.Length - 1; i++)
        {
            var valley = x[i + 1] - x[i] * x[i];
            value += 100 * valley * valley + (1 - x[i]) * (1 - x[i]);
            gradient[i] += -400 * x[i] * valley - 2 * (1 - x[i]);
            gradient[i + 1] += 200 * valley;
        }

        return new Evaluation<double>(value, gradient);
    }
}
