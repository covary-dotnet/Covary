using System.Numerics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The Cholesky factorisation of a sparse matrix $A$ that is symmetric and positive definite, to solve $Ax = b$
/// directly.
/// </summary>
/// <remarks>
/// Use it where the factor stays sparse, as for a grid in two dimensions or a road network, and above all for several
/// $b$ or a badly conditioned $A$. In a large grid in three dimensions the factor fills up, and
/// <see cref="ConjugateGradient{T}"/> is faster. If $A$ is not symmetric, use <see cref="SparseLu{T}"/>.
/// </remarks>
public sealed class SparseCholesky<T> where T : IFloatingPointIeee754<T>
{
    // row and column k of L belong to unknown _order[k] of A
    private readonly int[] _order;
    private readonly T[] _diagonal;

    // the entries of L below its diagonal, column by column and from top to bottom
    private readonly List<(int Row, T Value)>[] _columns;

    // so that Solve can put its answer back into the equations
    private readonly SparseMatrix<T> _a;

    private SparseCholesky(SparseMatrix<T> a, int[] order, T[] diagonal, List<(int Row, T Value)>[] columns)
    {
        _a = a;
        _order = order;
        _diagonal = diagonal;
        _columns = columns;

        // det(A) = det(L)^2, and det(L) is the product of its diagonal
        LogDeterminant = T.CreateChecked(2) * diagonal.Aggregate(T.Zero, (sum, value) => sum + T.Log(value));
    }

    /// <summary>$\log \det A$. The determinant itself is often too small or too large to store.</summary>
    public T LogDeterminant { get; }

    /// <summary>Factorises $A$ into $LL^T$, with its rows and columns in another order.</summary>
    /// <param name="a">
    /// Both halves have to be stored. They may differ by rounding, as in <see cref="Cholesky{T}"/>: for a double, by up
    /// to $6 \times 10^{-6}$ of the product of the two standard deviations.
    /// </param>
    /// <exception cref="CalculationException">
    /// $A$ is not positive definite, or so close to singular that rounding can change an answer by a tenth or more. The
    /// limit is a condition number of about $5 \times 10^{14}$ in the 1-norm for a double, as in Cholesky.
    /// </exception>
    public static SparseCholesky<T> Factorize(SparseMatrix<T> a)
    {
        ArgumentNullException.ThrowIfNull(a);
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));
        CheckSymmetric(a, nameof(a));

        var n = a.Rows;
        var order = MinimumDegree.FindOrder(a);
        var rows = LowerRows(a, order);
        var columns = Array.ConvertAll(order, _ => new List<(int Row, T Value)>());
        var diagonal = new T[n];
        var tree = new EliminationTree(n);
        var row = new T[n]; // row k while it is worked out, and 0 between rows

        // L * L^T = A gives row k of L from the rows above it, from left to right:
        // l_{k,j} = (a_{k,j} - sum_{i<j}(l_{k,i} * l_{j,i})) / l_{j,j}
        // l_{k,k} = root(a_{k,k} - sum_{j<k}(l_{k,j}^2))
        for (var k = 0; k < n; k++)
        {
            foreach (var (j, value) in rows[k]) row[j] = value;

            var pivot = row[k];
            foreach (var j in tree.FindRow(k, rows[k].Select(entry => entry.Column)))
            {
                var value = row[j] / diagonal[j];
                row[j] = T.Zero;

                // as soon as l_{k,j} is known, subtract its term from every sum to its right
                foreach (var (i, below) in columns[j]) row[i] -= value * below;
                pivot -= value * value;
                columns[j].Add((k, value));
            }

            if (!(pivot > T.Zero)) throw NotPositiveDefinite(order[k]);

            diagonal[k] = T.Sqrt(pivot);
            row[k] = T.Zero;
        }

        // rounding can leave a little above 0 where a pivot should be 0, and errors grow from row to row, so no limit
        // on a pivot finds every singular matrix. Rounding moves x by up to the condition number times epsilon
        var cholesky = new SparseCholesky<T>(a, order, diagonal, columns);
        if (Conditioning.IsTooUncertain(cholesky.ConditionNumber() * Rounding.MachineEpsilon<T>(), T.One))
        {
            // name the row that keeps the smallest share of its a_{k,k}
            var variances = a.Diagonal();
            var weakest = Enumerable.Range(0, n).MinBy(k => diagonal[k] * diagonal[k] / variances[order[k]]);
            throw NotPositiveDefinite(order[weakest]);
        }

        return cholesky;
    }

    private static CalculationException NotPositiveDefinite(int row) => new(
        $"Matrix is not positive definite, to within rounding (row {row}). If every row adds up to 0, any constant " +
        "can be added to the answer, so fix one unknown. Otherwise, use SparseLu");

    /// <summary>
    /// Estimates how many times larger a relative error in A can be in x, once the units are taken out of both.
    /// </summary>
    private T ConditionNumber()
    {
        // as in Cholesky, divide a_{i,j} by root(a_{i,i} * a_{j,j}), which leaves correlations C without units
        // the number is norm(C) * norm(C^-1), where the norm is the largest sum of magnitudes in a row
        var deviations = Vector<T>.Create(_a.Rows, i => T.Sqrt(_a[i, i]));
        var sums = new T[_a.Rows];
        foreach (var (row, column, value) in _a.Entries)
        {
            sums[row] += T.Abs(value) / (deviations[row] * deviations[column]);
        }

        // C * x = v is A * (x / deviations) = v * deviations. C is symmetric, so C^-1 is its own transpose
        Vector<T> SolveC(Vector<T> v) => Substitute(v.PointwiseMultiply(deviations)).PointwiseMultiply(deviations);

        return sums.Aggregate(T.Zero, T.Max)
               * T.CreateChecked(Conditioning.EstimateNorm<T>(_a.Rows, SolveC, SolveC));
    }

    /// <summary>Finds $x$ where $Ax = b$, for the matrix $A$ that was factorised.</summary>
    /// <remarks>As in Lu, the error is compared with the largest unknown.</remarks>
    /// <exception cref="CalculationException">
    /// Rounding can change an unknown by a tenth of the largest one or more.
    /// </exception>
    public Vector<T> Solve(ReadOnlySpan<T> b)
    {
        if (b.Length != _a.Rows)
            throw new ArgumentException($"Expected {_a.Rows} values, but got {b.Length}", nameof(b));
        CheckFinite(b, nameof(b));

        // A^T = A, so solving with either is the same
        return Conditioning.SolveAndCheck(_a, Vector<T>.From(b), Substitute, Substitute);
    }

    private Vector<T> Substitute(Vector<T> b)
    {
        var z = Array.ConvertAll(_order, unknown => b[unknown]);

        // A = L * L^T, so solve L * z = b first, from the top: z_i = (b_i - sum_{k<i}(l_{i,k} * z_k)) / l_{i,i}
        // L is stored by columns, so once z_k is known, subtract its term from every sum below it
        for (var k = 0; k < z.Length; k++)
        {
            z[k] /= _diagonal[k];
            foreach (var (row, value) in _columns[k]) z[row] -= value * z[k];
        }

        // then L^T * x = z from the bottom: x_k = (z_k - sum_{i>k}(l_{i,k} * x_i)) / l_{k,k}
        // x takes the place of z, and goes back into the order of A
        var x = new Vector<T>(z.Length);
        for (var k = z.Length - 1; k >= 0; k--)
        {
            foreach (var (row, value) in _columns[k]) z[k] -= value * z[row];
            z[k] /= _diagonal[k];
            x[_order[k]] = z[k];
        }

        return x;
    }

    /// <summary>The rows of A in the new order, each up to its diagonal.</summary>
    private static List<(int Column, T Value)>[] LowerRows(SparseMatrix<T> a, int[] order)
    {
        var places = new int[order.Length];
        for (var k = 0; k < order.Length; k++) places[order[k]] = k;

        var rows = Array.ConvertAll(order, _ => new List<(int Column, T Value)>());
        foreach (var (row, column, value) in a.Entries)
        {
            if (places[column] <= places[row]) rows[places[row]].Add((places[column], value));
        }

        return rows;
    }
}
