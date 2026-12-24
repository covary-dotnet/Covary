using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>A product, LU and QR of the same matrix.</summary>
[MemoryDiagnoser]
public class MatrixBenchmarks
{
    private Matrix<double> _a = null!;

    [Params(10, 100, 500)]
    public int Size { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        // the diagonal is larger than the rest of its row, so the matrix is far from singular
        _a = Matrix<double>.Create(Size, Size, (i, j) => i == j ? Size : Math.Cos(i + j));
    }

    [Benchmark]
    public Matrix<double> Multiply() => _a * _a;

    [Benchmark]
    public Lu<double> Lu() => Lu<double>.Factorize(_a);

    [Benchmark]
    public Qr<double> Qr() => Qr<double>.Factorize(_a);
}
