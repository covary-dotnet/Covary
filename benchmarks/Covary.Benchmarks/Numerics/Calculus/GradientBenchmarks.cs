using BenchmarkDotNet.Attributes;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.Calculus;

/// <summary>
/// The gradient of a logistic regression, by hand, and by automatic differentiation in reverse and forward mode.
/// </summary>
[MemoryDiagnoser]
public class GradientBenchmarks
{
    private const int Rows = 1000;

    private Matrix<double> _x = null!;
    private Matrix<Dual> _dualX = null!;
    private Vector<double> _y = null!;
    private Vector<double> _weights = null!;

    [Params(5, 20, 50)]
    public int Inputs { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(1);
        _x = Matrix<double>.Create(Rows, Inputs, (_, _) => random.NextDouble() - 0.5);
        _dualX = Matrix<Dual>.Create(Rows, Inputs, (i, j) => _x[i, j]);
        _y = Vector<double>.Create(Rows, _ => random.Next(2));
        _weights = Vector<double>.Create(Inputs, _ => random.NextDouble() - 0.5);
    }

    [Benchmark(Baseline = true)]
    public Evaluation<double> ByHand()
    {
        var scores = _x * _weights;
        var value = -scores.Dot(_y);
        var gradient = new Vector<double>(Inputs);
        for (var i = 0; i < Rows; i++)
        {
            var exp = Math.Exp(-Math.Abs(scores[i]));
            var share = scores[i] > 0 ? 1 / (1 + exp) : exp / (1 + exp);
            value += Math.Max(scores[i], 0) + Math.Log(1 + exp);

            var row = _x.Row(i);
            var error = share - _y[i];
            for (var j = 0; j < Inputs; j++) gradient[j] += error * row[j];
        }

        return new Evaluation<double>(value, gradient);
    }

    [Benchmark]
    public Evaluation<double> ByReverseMode() => Gradient.ByReverseMode(weights =>
    {
        var scores = _x * weights;
        return scores.Map(Softplus).Sum() - scores.Dot(_y);
    }, _weights);

    [Benchmark]
    public Evaluation<double> ByForwardMode() => Gradient.At(weights =>
    {
        var scores = _dualX * weights;
        Dual sum = 0;
        for (var i = 0; i < Rows; i++) sum += Softplus(scores[i]) - scores[i] * _y[i];
        return sum;
    }, _weights);

    /// <summary>log(1 + e^z), written so that e^z cannot overflow.</summary>
    private static Dual Softplus(Dual z) => Dual.Max(z, 0) + Dual.Log(1 + Dual.Exp(-Dual.Abs(z)));
}
