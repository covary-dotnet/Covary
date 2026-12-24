using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>The eigenvalues of a symmetric matrix and the singular values of a square one, with vectors.</summary>
public class SpectrumBenchmarks
{
    private Matrix<double> _square = null!;
    private Matrix<double> _symmetric = null!;

    [Params(8, 32, 128)]
    public int Rows { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(1);
        _square = Matrix<double>.Create(Rows, Rows, (_, _) => 2 * random.NextDouble() - 1);
        _symmetric = _square + _square.Transpose();
    }

    [Benchmark]
    public SymmetricEigen<double> SymmetricEigen() => SymmetricEigen<double>.Factorize(_symmetric);

    [Benchmark]
    public Svd<double> Svd() => Svd<double>.Factorize(_square);
}
