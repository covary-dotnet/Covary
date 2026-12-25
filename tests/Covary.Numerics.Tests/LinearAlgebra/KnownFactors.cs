using Covary.Numerics.LinearAlgebra;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// A = L * D * U in small whole numbers. L has 1s on its diagonal and up to Below entries under each, U the same to the
/// right, and D has the pivots. One of these is Weak: nearly 0, or 0, and then A is singular. Each row has a unit.
/// </summary>
/// <remarks>
/// The entries of L can be made smaller by 2^LowerPower. If rows 1 and 2, 3 and 4 and so on are then swapped, tiny
/// entries stand on the diagonal, which only a swap keeps out of the pivots.
/// <para>
/// If A is symmetric, U is L^T, and the columns have the units of the rows. Every list starts again when it ends.
/// </para>
/// </remarks>
internal sealed record KnownFactors(
    int Size, bool IsSymmetric, bool PairsSwapped, int LowerPower, int[] Lower, int Below, int[] Upper, int Above,
    int[] Pivots, int WeakAt, double Weak, int[] Units)
{
    public static Generator<KnownFactors> Draw(Generator<bool> isSymmetric, Generator<double> weak, int unit) =>
        from size in Generate.Frequency(
            (6, Generate.Between(1, 5)), (3, Generate.Between(1, 12)), (1, Generate.Between(1, 60)))
        from symmetric in isSymmetric
        from swapped in Generate.Boolean()
        from lowerPower in Generate.Frequency(
            (2, Generate.Constant(0)), (1, Generate.Constant(-60)), (1, Generate.Between(-60, 0)))
        from lower in Factor
        from below in Generate.Between(1, 4)
        from upper in Factor
        from above in Generate.Between(1, 4)
        from pivots in Generate.Between(1, 3).Array(1, 4)
        from weakAt in Generate.Between(0, size - 1)
        from drawn in weak
        from units in Generate.Frequency(
            (1, Generate.Constant(0)), (1, Generate.Between(-unit, unit))).Array(1, 5)
        select new KnownFactors(
            size, symmetric, swapped && !symmetric, lowerPower, lower, below, symmetric ? lower : upper,
            symmetric ? below : above, pivots, weakAt, drawn, units);

    // up to 3, because dividing by 1 and 2 alone never rounds
    private static Generator<int[]> Factor { get; } =
        Generate.Frequency((1, Generate.Constant(0)), (3, Generate.Between(-3, 3))).Array(1, 7);

    public double RowUnit(int i) => Math.ScaleB(1, Units[i % Units.Length]);

    public double ColumnUnit(int j) => IsSymmetric ? RowUnit(j) : 1;

    public double Pivot(int k) => k == WeakAt ? Weak : Pivots[k % Pivots.Length];

    public double L(int i, int j) => i == j ? 1 : Math.ScaleB(Entry(Lower, Below, i - j, j), LowerPower);

    public double U(int i, int j) => IsSymmetric ? L(j, i) : Entry(Upper, Above, j - i, i);

    private static double Entry(int[] numbers, int band, int distance, int start) =>
        distance == 0 ? 1 : distance < 0 || distance > band ? 0 : numbers[(5 * start + distance) % numbers.Length];

    // 0 and 1 change places, 2 and 3, and so on. The last of an odd number stays
    private int Place(int i) => PairsSwapped && (i ^ 1) < Size ? i ^ 1 : i;

    public Matrix<double> A() => Matrix<double>.Create(Size, Size, (row, j) =>
    {
        var i = Place(row);
        var sum = 0.0;
        for (var k = Math.Max(0, Math.Max(i - Below, j - Above)); k <= Math.Min(i, j); k++)
        {
            sum += L(i, k) * Pivot(k) * U(k, j);
        }

        return sum * RowUnit(row) * ColumnUnit(j);
    });

    /// <summary>
    /// At least |A^-1| * v, for a v with nothing below 0. It solves L * D * U * x = v with a plus for every minus, so
    /// that nothing cancels.
    /// </summary>
    public double[] MostFrom(double[] v)
    {
        double[] x = [.. v.Select((_, i) => v[Place(i)] / RowUnit(Place(i)))];
        for (var i = 0; i < Size; i++)
        {
            for (var j = Math.Max(0, i - Below); j < i; j++) x[i] += Math.Abs(L(i, j)) * x[j];
        }

        for (var i = Size - 1; i >= 0; i--)
        {
            x[i] /= Math.Abs(Pivot(i));
            for (var j = i + 1; j <= Math.Min(Size - 1, i + Above); j++) x[i] += Math.Abs(U(i, j)) * x[j];
        }

        return [.. x.Select((value, i) => value / ColumnUnit(i))];
    }
}
