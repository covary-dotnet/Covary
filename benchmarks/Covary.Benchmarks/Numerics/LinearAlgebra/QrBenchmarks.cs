using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>
/// Factorising a square matrix, and a tall one as in a regression with 5 inputs, before and after they are measured
/// from their means.
/// </summary>
public class QrBenchmarks
{
    private Matrix<double> _square = null!;
    private Matrix<double> _tall = null!;
    private Matrix<double> _tallCentered = null!;

    [Params(32, 256)]
    public int Columns { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(1);
        _square = Matrix<double>.Create(Columns, Columns, (_, _) => 2 * random.NextDouble() - 1);

        // from 0 to 10, every column has a large part along [1, 1, ...], and from -5 to 5 hardly any
        _tall = Matrix<double>.Create(200 * Columns, 5, (_, _) => 10 * random.NextDouble());
        _tallCentered = Matrix<double>.Create(_tall.Rows, _tall.Columns, (i, j) => _tall[i, j] - 5);
    }

    [Benchmark]
    public Qr<double> FactorizeSquare() => Qr<double>.Factorize(_square);

    [Benchmark]
    public Qr<double> FactorizeTall() => Qr<double>.Factorize(_tall);

    [Benchmark]
    public Qr<double> FactorizeTallCentered() => Qr<double>.Factorize(_tallCentered);
}
