using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Least squares where no answer may be below 0: the $x \ge 0$ that brings $Ax$ closest to $b$, such as how much of
/// each dye is in a mixture. If they can be below 0, use <see cref="Qr{T}"/>.
/// </summary>
public static class NonNegativeLeastSquares
{
    /// <summary>
    /// Finds the $x$ that makes the length of $Ax - b$ as small as possible, with every $x_j$ at least 0. For a
    /// mixture, $A$ has a column for each dye alone, and $b$ is the mixture.
    /// </summary>
    /// <remarks>
    /// An amount that is held at 0 is exactly 0. It does not prove that nothing is there, only that more of it would
    /// not fit better by more than rounding. That is a few $10^{-15}$ of $b$, and more if the columns are nearly
    /// dependent. Rounding can also leave $10^{-16}$ of one that is not there. There are no standard errors, because
    /// the limit at 0 spoils them. For an interval, fit many times with <see cref="Statistics.Bootstrap"/>.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Many answers may be equally close, as with two equal columns. The limit is that of <see cref="Qr{T}"/>, a
    /// condition number of about $5 \times 10^{14}$ for a double.
    /// </exception>
    public static Vector<T> SolveClosest<T>(Matrix<T> a, ReadOnlySpan<T> b) where T : IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(a);
        if (a.Rows == 0 || a.Columns == 0) throw new ArgumentException("At least one value is required", nameof(a));
        if (b.Length != a.Rows) throw new ArgumentException($"Expected {a.Rows} values, but got {b.Length}", nameof(b));
        CheckFinite(a, nameof(a));
        CheckFinite(b, nameof(b));

        // to choose the columns, divide each by its largest value, so that a square cannot overflow
        // the fits use them as they are, and b divided by a power of 2, which rounds nothing
        var columns = a.Transpose();
        Qr<T>.DivideByLargest(columns);
        var scaled = columns.Transpose();
        var exponent = NumberSize.Exponent(T.Abs(TensorPrimitives.MaxMagnitude(b)));
        var target = Vector<T>.From([.. b.ToArray().Select(value => T.ScaleB(value, -exponent))]);

        // the method of Lawson and Hanson: each x is held at 0, or free. Begin with all of them held
        // 1. let go of the held one that brings A * x closest to b
        // 2. fit the free ones by ordinary least squares. If some come out below 0, go only as far towards that fit as
        //    the first one that reaches 0, hold it there, and fit again
        // each round is closer than the last, so no set of free ones comes back, and it ends
        var x = new Vector<T>(a.Columns);
        var free = new List<int>();

        // most problems let go of each one once. Only rounding could make it go on
        for (var round = 0; round < 10 * a.Columns; round++)
        {
            var (next, tied) = ChooseToLetGo(scaled, target, free);
            if (next is null)
            {
                // some of a tied column could replace what the free ones do. With two equal columns, 4 and 0 fit as
                // well as 1 and 3. If the free and the tied ones are independent, there is only one answer
                if (Qr<T>.TryFactorize(ColumnsOf(scaled, [.. free, .. tied]), out _) is null)
                {
                    // the tied ones are at 0 here, so this fit does not need them. It may need any of the free ones
                    throw new CalculationException(
                        "Many answers may be equally close, because some columns are linear combinations of others, " +
                        "to within rounding. To get one of the closest, leave out each of these columns: " +
                        string.Join(", ", tied));
                }

                return Vector<T>.Create(a.Columns, j => T.ScaleB(x[j], exponent));
            }

            free.Add(next.Value);
            FitFree(a, target, free, x);
        }

        throw new CalculationException(
            "No answer was found, because rounding became too large. Some columns may be nearly made up of others");
    }

    /// <summary>
    /// The held column that brings the fit closest to b if it is let go, or null if none does. The tied ones make no
    /// difference to it, apart from rounding.
    /// </summary>
    private static (int? Next, List<int> Tied) ChooseToLetGo<T>(Matrix<T> a, Vector<T> b, List<int> free)
        where T : IFloatingPointIeee754<T>
    {
        var fit = free.Count == 0 ? null : Factorize(a, free);
        var columns = ColumnsOf(a, free);
        Vector<T> Unexplained(Vector<T> v) => fit is null ? v : v - columns * fit.SolveOnce(v);

        // the residual is what the free columns cannot explain of b, and part is what they cannot explain of a held one
        // only that part is new. The more it points the way of the residual, the closer the fit gets
        // the residual is orthogonal to the free columns, so on paper column . residual is the same as part . residual
        // but if the free ones nearly make up the column, it is mostly rounding, and the method would stop too early
        var residual = Unexplained(b);
        var (next, most) = ((int?)null, T.Zero);
        var tied = new List<int>();
        for (var j = 0; j < a.Columns; j++)
        {
            if (free.Contains(j)) continue;
            var column = a.Column(j);
            var part = Unexplained(column);
            var product = part.Dot(residual);

            // each of the two is off by about epsilon of what it was made from. Allow 10 times as much
            var rounding = T.CreateChecked(10) * Rounding.MachineEpsilon<T>()
                * (column.Norm * residual.Norm + part.Norm * b.Norm);
            if (T.Abs(product) <= rounding) tied.Add(j);
            else if (product / part.Norm > most) (next, most) = (j, product / part.Norm);
        }

        return (next, tied);
    }

    /// <summary>Fits the free ones, and holds those that would go below 0.</summary>
    private static void FitFree<T>(Matrix<T> a, Vector<T> b, List<int> free, Vector<T> x)
        where T : IFloatingPointIeee754<T>
    {
        while (free.Count > 0)
        {
            var fit = Factorize(a, free).SolveClosest(b);

            // from x towards the fit, x[j] reaches 0 after the share x[j] / (x[j] - fit[k]) of the way
            var (share, first) = (T.One, -1);
            for (var k = 0; k < free.Count; k++)
            {
                if (fit[k] > T.Zero) continue;
                var reached = x[free[k]] / (x[free[k]] - fit[k]);
                if (first < 0 || reached < share) (share, first) = (reached, free[k]);
            }

            for (var k = 0; k < free.Count; k++)
            {
                x[free[k]] = first < 0 ? fit[k] : x[free[k]] + share * (fit[k] - x[free[k]]);
            }

            if (first < 0) return;
            x[first] = T.Zero;
            free.RemoveAll(j => x[j] == T.Zero);
        }
    }

    private static Qr<T> Factorize<T>(Matrix<T> a, List<int> columns) where T : IFloatingPointIeee754<T> =>
        // the others were independent before the last one was let go
        Qr<T>.TryFactorize(ColumnsOf(a, columns), out _)
        ?? throw new CalculationException(
            $"Column {columns[^1]} is a linear combination of other columns, to within rounding, so many answers may " +
            "be equally close. Leave out that column");

    private static Matrix<T> ColumnsOf<T>(Matrix<T> a, List<int> columns) where T : IFloatingPointIeee754<T> =>
        Matrix<T>.Create(a.Rows, columns.Count, (i, k) => a[i, columns[k]]);
}
