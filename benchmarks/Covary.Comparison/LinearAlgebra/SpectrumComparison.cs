using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.LinearAlgebra;

/// <summary>
/// The eigenvalues and eigenvectors of a symmetric matrix, and the singular values and vectors of a square one.
/// </summary>
[BenchmarkCategory("Linear algebra")]
public class SpectrumComparison : Comparison
{
    // no 1024: the Jacobi method in Covary takes too long there to repeat it
    [Params(32, 128, 512)]
    public int Rows { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        Library.LoadMatrices(Inputs.Square(Rows), Inputs.PositiveDefinite(Rows), Inputs.Values(Rows, -1, 1));
    }

    [Benchmark(Description = "Symmetric eigenvalues and vectors")]
    public object SymmetricEigen() => Library.SymmetricEigen();

    [Benchmark(Description = "Singular values and vectors")]
    public object Svd() => Library.Svd();
}
