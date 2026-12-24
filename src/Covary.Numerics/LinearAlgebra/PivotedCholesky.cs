using System.Numerics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>Finds $R$ where $R R^T = A$, for a covariance matrix $A$ that ordinary Cholesky may refuse.</summary>
/// <remarks>
/// A covariance is only semidefinite when some of its values are fully determined by others. In
/// $\begin{pmatrix} 1 &amp; 1 \\ 1 &amp; 1 \end{pmatrix}$ the second value always equals the first, so once the first
/// is known, the second has no variance left. Ordinary Cholesky divides by the root of what is left, in later rows and
/// in every solve, so it refuses a 0.
/// </remarks>
public sealed class PivotedCholesky<T> where T : IFloatingPointIeee754<T>
{
    // rows are in the original order, with one column for each pivot
    private readonly Matrix<T> _root;

    private PivotedCholesky(Matrix<T> root)
    {
        _root = root;
    }

    /// <summary>The number of columns in $R$: how many independent values are enough to produce every row.</summary>
    public int Rank => _root.Columns;

    /// <summary>
    /// Finds $R$ where $RR^T = A$, with every entry on and below the diagonal within 10 times the tolerance, apart from
    /// rounding. A matrix that close to a covariance may be accepted too.
    /// </summary>
    /// <param name="a">
    /// A square, finite and symmetric matrix. The entries on and below the diagonal are used, and those above may
    /// differ from them by the tolerance. The halves of an inverse can differ by more, so pass their mean.
    /// </param>
    /// <param name="tolerance">
    /// The variance that is small enough to ignore. If it is below the rounding error, a valid covariance can be
    /// refused, so for a double start with $10^{-12}$ times the largest variance.
    /// </param>
    /// <remarks>
    /// If $A$ came from a subtraction, take $10^{-12}$ times the largest variance before it as the tolerance, because
    /// the rounding errors are about $10^{-16}$ of that variance. One tolerance only suits values in the same units, so
    /// divide each by its standard deviation first if they differ.
    /// </remarks>
    /// <exception cref="CalculationException">$A$ is not a covariance: it is not positive semidefinite.</exception>
    public static PivotedCholesky<T> Factorize(Matrix<T> a, T tolerance) => Factorize(a, tolerance, nameof(a));

    /// <summary>An error uses the given name for the matrix, so a caller can report its own parameter.</summary>
    internal static PivotedCholesky<T> Factorize(Matrix<T> a, T tolerance, string name)
    {
        CheckSquare(a, name);
        CheckFinite(a, name);
        CheckNotNegative(tolerance, nameof(tolerance));
        CheckSymmetricWithin(a, tolerance, name);

        // leftover = a - R * R^T, the conditional covariance: what is left once the values already picked are known
        // the two halves of a may differ by the tolerance, so use the lower one for both
        var n = a.Rows;
        var leftover = Matrix<T>.CreateSymmetric(n, (i, j) => a[i, j]);
        var columns = new List<Vector<T>>();

        while (columns.Count < n)
        {
            // the pivot: the largest variance is furthest from rounding error, so it is the safest one to divide by
            var p = FindPivot(leftover);
            if (leftover[p, p] <= tolerance) break;

            // learning value p lowers the covariance of i and j by leftover_{i,p} * leftover_{j,p} / leftover_{p,p}
            // with column_i = leftover_{i,p} / root(leftover_{p,p}), that is column_i * column_j
            // for [2, 2; 2, 4], row 1 goes first: [2, 4] / root(4) = [1, 2], which leaves [1, 0; 0, 0]
            var pivot = T.Sqrt(leftover[p, p]);
            var column = Vector<T>.Create(n, i => leftover[i, p] / pivot);

            columns.Add(column);
            SubtractOuterProduct(leftover, column, p);
        }

        // in a covariance, |leftover_{i,j}| <= root(leftover_{i,i} * leftover_{j,j}), so small variances mean that
        // every entry is small. [0, 1; 1, 0] is not a covariance, and stops at once with a 1 left
        // 10 times the tolerance allows for rounding in the subtractions. The NaN from an overflow fails too
        var largest = leftover.LargestMagnitude;
        if (!(largest <= T.CreateChecked(10) * tolerance))
            throw new CalculationException(
                $"Matrix is not a covariance, as it is not positive semidefinite ({largest} is left unexplained)");

        return new PivotedCholesky<T>(Matrix<T>.Create(n, columns.Count, (i, k) => columns[k][i]));
    }

    /// <summary>
    /// Finds $Rz$, in the original row order, from the first Rank values of $z$. If they are independent draws from a
    /// standard normal, $Rz$ is a draw with the covariance that was factorised.
    /// </summary>
    public Vector<T> Multiply(ReadOnlySpan<T> z)
    {
        if (z.Length < Rank)
            throw new ArgumentException($"Expected at least {Rank} values, but got {z.Length}", nameof(z));

        return _root * Vector<T>.From(z[..Rank]);
    }

    private static int FindPivot(Matrix<T> leftover)
    {
        var best = 0;
        for (var i = 1; i < leftover.Rows; i++)
        {
            if (leftover[i, i] > leftover[best, best]) best = i;
        }

        return best;
    }

    /// <summary>Subtracts column * column^T from the leftover, which finishes row p.</summary>
    private static void SubtractOuterProduct(Matrix<T> leftover, Vector<T> column, int p)
    {
        for (var i = 0; i < leftover.Rows; i++)
        {
            var row = leftover.WritableRow(i);
            Entries.MultiplyAdd(column.AsSpan(), -column[i], row, row);
        }

        // row p is now 0 except for rounding error. Clear it, so it cannot be picked again
        leftover.WritableRow(p).Clear();
    }
}
