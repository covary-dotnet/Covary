using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>
/// Factorising a covariance matrix with and without pivoting, then solving and inverting with the factors.
/// </summary>
[MemoryDiagnoser]
public class CholeskyBenchmarks
{
    private Matrix<double> _smooth = null!;
    private Matrix<double> _a = null!;
    private Vector<double> _b = null!;
    private Cholesky<double> _cholesky = null!;

    // Factorize works in blocks of 64 columns, so 16 and 64 rows are a single block
    [Params(16, 64, 128, 256, 512)]
    public int Size { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        // smooth_{i,j} = exp(-d^2 / 2), which is close to singular because neighbouring rows are almost the same
        _smooth = Matrix<double>.Create(Size, Size, (i, j) =>
        {
            var d = 10.0 * (i - j) / (Size - 1);
            return Math.Exp(-d * d / 2);
        });

        // noise on the diagonal keeps it positive definite
        _a = _smooth + 0.2 * Matrix<double>.Identity(Size);

        _b = Vector<double>.Create(Size, i => Math.Sin(i));
        _cholesky = Cholesky<double>.Factorize(_a);
    }

    [Benchmark]
    public Cholesky<double> Factorize() => Cholesky<double>.Factorize(_a);

    [Benchmark]
    public PivotedCholesky<double> FactorizePivoted() => PivotedCholesky<double>.Factorize(_a, 1e-12);

    /// <summary>Stops early, because a few columns are enough to explain every row.</summary>
    [Benchmark]
    public PivotedCholesky<double> FactorizePivotedSmooth() => PivotedCholesky<double>.Factorize(_smooth, 1e-12);

    [Benchmark]
    public Matrix<double> SolveLower() => _cholesky.SolveLower(_a);

    [Benchmark]
    public Vector<double> Solve() => _cholesky.Solve(_b);

    [Benchmark]
    public Matrix<double> Inverse() => _cholesky.Inverse();
}
