using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.LinearAlgebra;

/// <summary>Multiplying dense matrices, factorising them, and solving A * x = b with the factors.</summary>
[BenchmarkCategory("Linear algebra")]
public class MatrixComparison : Comparison
{
    [Params(32, 128, 512, 1024)]
    public int Rows { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        Library.LoadMatrices(Inputs.Square(Rows), Inputs.PositiveDefinite(Rows), Inputs.Values(Rows, -1, 1));
    }

    [Benchmark(Description = "Multiply")]
    public object Multiply() => Library.Multiply();

    [Benchmark(Description = "Cholesky")]
    public object Cholesky() => Library.Cholesky();

    [Benchmark(Description = "LU")]
    public object Lu() => Library.Lu();

    [Benchmark(Description = "QR")]
    public object Qr() => Library.Qr();

    [Benchmark(Description = "Solve, once Cholesky is done")]
    public object SolveWithCholesky() => Library.SolveWithCholesky();

    [Benchmark(Description = "Solve, once LU is done")]
    public object SolveWithLu() => Library.SolveWithLu();
}
