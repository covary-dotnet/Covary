using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// Least squares in exact fractions, from A^T * A * x = A^T * b. In fractions nothing is lost by squaring A.
/// </summary>
internal sealed class NormalEquations(Matrix<double> a, Vector<double> b)
{
    private readonly int[] _all = [.. Enumerable.Range(0, a.Columns)];

    /// <summary>A^T * A</summary>
    public Fraction[][] Square { get; } =
        [.. Columns(a).Select(v => Columns(a).Select(w => Product(v, w)).ToArray())];

    /// <summary>A^T * b</summary>
    public Fraction[] Target { get; } = [.. Columns(a).Select(v => Product(v, Exactly(b)))];

    /// <summary>The closest x, or null if some columns are dependent.</summary>
    public Fraction[]? Solve() => Solve(_all);

    /// <summary>The closest x that is 0 in every column but the free ones.</summary>
    public Fraction[]? Solve(int[] free)
    {
        // Gauss-Jordan elimination, on the rows and columns of the free ones
        Fraction[][] rows = [.. Square.Select(row => row.ToArray())];
        Fraction[] right = [.. Target];
        foreach (var p in free)
        {
            if (rows[p][p] == 0) return null;
            foreach (var i in free.Where(i => i != p))
            {
                var factor = rows[i][p] / rows[p][p];
                foreach (var j in free) rows[i][j] -= factor * rows[p][j];
                right[i] -= factor * right[p];
            }
        }

        return [.. _all.Select(j => free.Contains(j) ? right[j] / rows[j][j] : 0)];
    }

    private static Fraction[][] Columns(Matrix<double> a) =>
        [.. Enumerable.Range(0, a.Columns).Select(j => Exactly(a.Column(j)))];

    private static Fraction[] Exactly(Vector<double> v) => [.. v.ToArray().Select(value => (Fraction)value)];

    private static Fraction Product(Fraction[] v, Fraction[] w) =>
        v.Zip(w, (left, right) => left * right).Aggregate((sum, term) => sum + term);
}
