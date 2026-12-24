using Covary.Numerics.LinearAlgebra;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// The eigenvalues 0, Gap, 2 * Gap and so on in a chain, where each but the first has a 1 above it, and Others with
/// nothing above them. With a small Gap the vectors of the chain are almost dependent. In a long chain they can be
/// so all together, while no two of them are. With a Gap of 0 there is only one vector.
/// </summary>
/// <remarks>
/// A mirror hides all this. Then the matrix is made smaller by 2^Link, Shift is added to its diagonal, and the axes get
/// units. None of these makes the vectors more or less dependent.
/// </remarks>
internal sealed record ChainOfValues(
    int Length, double Gap, int[] Others, int[] Mirror, int Link, int Shift, int[] Units)
{
    public static Generator<ChainOfValues> Draw { get; } =
        from length in Generate.Between(1, 10)
        from gap in Generate.Frequency((1, Generate.Constant(0.0)), (3, Halved(6)), (2, Halved(30)))
        from others in Generate.Elements(-7, -5, -3).Array(1, 3)
        from mirror in Generate.Elements(1, -1, 3).Array(1, 4)
        from link in Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-20, 0)))
        from shift in Generate.Between(-1, 1)
        from units in Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-13, 13))).Array(1, 5)
        select new ChainOfValues(length, gap, others, mirror, link, shift, units);

    private static Generator<double> Halved(int most) =>
        Generate.Between(0, most).Select(halvings => Math.ScaleB(1, -halvings));

    public Matrix<double> A()
    {
        var n = Length + Others.Length;
        var chain = Matrix<double>.Create(n, n, (i, j) =>
            i == j ? i < Length ? i * Gap : Others[i - Length] : j == i + 1 && j < Length ? 1 : 0);

        // the mirror I - 2 * u * u^T / (u . u). Its first entry is unlike the others, or it could just swap two axes
        var u = Vector<double>.Create(n, i => i == 0 ? 2 : Mirror[i % Mirror.Length]);
        var mirror = Matrix<double>.Identity(n) - u.OuterProduct(u) * (2 / u.Dot(u));
        var hidden = mirror * chain * mirror;

        double Unit(int i) => Math.ScaleB(1, Units[i % Units.Length]);
        return Matrix<double>.Create(n, n, (i, j) =>
            (Math.ScaleB(hidden[i, j], Link) + (i == j ? Shift : 0)) * Unit(i) / Unit(j));
    }

    /// <summary>
    /// The sine of the smallest angle between an eigenvector and the span of the others. For x and y with
    /// A * x = value * x and y^T * A = value * y^T, it is |y . x| / (|y| * |x|), as y is at right angles to the others.
    /// </summary>
    public double SmallestSine() => Length == 1 ? 1 : Enumerable.Range(0, Length).Min(k =>
    {
        // the rows of the chain give x_i = x_{i+1} / ((k - i) * Gap) above k, and its columns give y_i below k
        // with x_k = y_k = 1, y . x is 1
        double x = 1, y = 1, lengthX = 1, lengthY = 1;
        for (var i = k - 1; i >= 0; i--) lengthX = double.Hypot(lengthX, x /= (k - i) * Gap);
        for (var i = k + 1; i < Length; i++) lengthY = double.Hypot(lengthY, y /= (k - i) * Gap);

        return 1 / lengthX / lengthY;
    });
}
