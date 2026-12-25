using Covary.Numerics.LinearAlgebra;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// Mirror(Left) * S * Mirror(Right), where S has Stretches on its diagonal, again and again from the first. A mirror
/// keeps every length, so the singular values are the stretches, without their signs. With Left on
/// both sides the matrix is symmetric, and they are the eigenvalues.
/// </summary>
internal sealed record KnownStretches(int Rows, int Columns, double[] Stretches, int[] Left, int[] Right)
{
    /// <summary>
    /// Whole numbers up to 9, often times a power of 2 down to 2^-halvings. Some are 0, and many are equal.
    /// </summary>
    public static Generator<KnownStretches> Draw(int fewest, int most, int halvings) => Generate.Build(
        Size,
        Size,
        Generate.Build(
            Generate.Between(fewest, most),
            Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-halvings, 0))),
            (digit, power) => Math.ScaleB(digit, power)).Array(1, 8),
        Generate.Between(-3, 3).Array(1, 5),
        Generate.Between(-3, 3).Array(1, 5),
        (rows, columns, stretches, left, right) => new KnownStretches(rows, columns, stretches, left, right));

    private static Generator<int> Size { get; } = Generate.Frequency(
        (6, Generate.Between(1, 5)), (3, Generate.Between(1, 12)), (1, Generate.Between(1, 50)));

    private double Stretch(int k) => Stretches[k % Stretches.Length];

    /// <summary>The first n stretches, from the largest to the smallest.</summary>
    public double[] InOrder(int n) => [.. Enumerable.Range(0, n).Select(Stretch).OrderDescending()];

    /// <summary>The largest and the smallest without their signs, for a matrix with Rows and Columns.</summary>
    internal double Largest => InOrder(Math.Min(Rows, Columns)).Max(Math.Abs);

    internal double Smallest => InOrder(Math.Min(Rows, Columns)).Min(Math.Abs);

    public Matrix<double> Any() => Multiply(Mirror(U(Left, Rows)), Mirror(U(Right, Columns)));

    public Matrix<double> Symmetric()
    {
        var mirror = Mirror(U(Left, Rows));
        var product = Multiply(mirror, mirror);
        return Matrix<double>.CreateSymmetric(Rows, (i, j) => product[i, j]);
    }

    private Matrix<double> Multiply(Matrix<double> left, Matrix<double> right) =>
        Matrix<double>.Create(left.Rows, right.Rows, (i, j) => Enumerable.Range(0, Math.Min(left.Rows, right.Rows))
            .Sum(k => left[i, k] * Stretch(k) * right[k, j]));

    private static Vector<double> U(int[] numbers, int size) =>
        Vector<double>.Create(size, i => numbers[i % numbers.Length]);

    /// <summary>I - 2 * u * u^T / (u . u), which sends u to -u, and keeps everything at right angles to it.</summary>
    internal static Matrix<double> Mirror(Vector<double> u)
    {
        var square = Math.Max(1, u.Dot(u)); // for u = 0 that leaves I

        return Matrix<double>.Create(u.Length, u.Length, (i, j) => (i == j ? 1 : 0) - 2 * u[i] * u[j] / square);
    }
}
