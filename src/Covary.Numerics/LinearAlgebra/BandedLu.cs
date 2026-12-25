using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.LinearAlgebra.NumberSize;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Solves $Ax = b$ for a banded matrix $A$, where each unknown touches only its neighbours, as in a spline or in one
/// step of a heat equation.
/// </summary>
/// <remarks>
/// It is Gaussian elimination, as in <see cref="Lu{T}"/>, that leaves out the zeros. For $n$ rows, with $l$ diagonals
/// below the main one and $u$ above it, the time to factorise grows with $n l (l + u)$, and not with $n^3$. So for
/// 2,000 rows it is twice that for 1,000. For a band of more than a few diagonals that are mostly 0, as for a grid,
/// <see cref="SparseLu{T}"/> is faster.
/// </remarks>
public sealed class BandedLu<T> where T : IFloatingPointIeee754<T>
{
    // both share one matrix: before the diagonal are the multiples that were taken away, and the rest is U
    private readonly BandedMatrix<T> _lu;

    // step k swapped rows k and _swaps[k]
    private readonly int[] _swaps;

    // a copy, so that Solve can put its answer back into the equations
    private readonly BandedMatrix<T> _a;

    private BandedLu(BandedMatrix<T> a, BandedMatrix<T> lu, int[] swaps)
    {
        _a = Copy(a, a.Above);
        _lu = lu;
        _swaps = swaps;
    }

    /// <summary>Finds what elimination does to $A$, so that Solve only has to do it to $b$.</summary>
    /// <exception cref="CalculationException">
    /// $A$ is singular, to within rounding: one of its rows is a combination of the others. A pivot counts as 0 under
    /// 100 epsilon of what elimination took from it, or about $2 \times 10^{-14}$ for a double.
    /// </exception>
    public static BandedLu<T> Factorize(BandedMatrix<T> a)
    {
        CheckFinite(a, nameof(a));

        // choosing the largest pivot swaps rows, and a row that moves up reaches further to the right. So U has up to
        // below + above diagonals above the main one. The first step on a matrix with one on each side:
        //
        // [ 1 1 0 0 ]           [ 4  1     1    0 ]
        // [ 4 1 1 0 ]    ->     [ 0  0.75 -0.25 0 ]
        // [ 0 4 1 1 ]           [ 0  4     1    1 ]
        // [ 0 0 4 1 ]           [ 0  0     4    1 ]
        var lu = Copy(a, a.Below + a.Above);
        var swaps = new int[a.Rows];

        // the total size of what elimination takes from each entry, which decides how far rounding can move it
        var taken = new BandedMatrix<T>(a.Rows, a.Below, a.Below + a.Above);

        for (var k = 0; k < a.Rows; k++)
        {
            // the rows further down do not contain unknown k yet
            var last = Math.Min(k + a.Below, a.Rows - 1);
            swaps[k] = FindPivot(lu, k, last);
            SwapRows(lu, k, swaps[k]);
            SwapRows(taken, k, swaps[k]);

            Conditioning.CheckPivot(lu[k, k], taken[k, k]);

            for (var i = k + 1; i <= last; i++)
            {
                Eliminate(lu, taken, k, i);
            }
        }

        return new BandedLu<T>(a, lu, swaps);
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
        var rightSide = Vector<T>.From(b);

        // solve again for what the first answer misses, and add that (iterative refinement)
        var x = Substitute(rightSide);
        x += Substitute(rightSide - _a * x);

        // the rule of Lu: |error| is at most |A^-1| * d, with d = |b - A * x| + epsilon * (|A| * |x| + |b|)
        // the inverse of a band has no zeros, but the estimate only solves with it, and never needs its entries
        var missed = rightSide - _a * x;
        var sizes = Magnitudes(_a) * Magnitudes(x) + Magnitudes(rightSide);
        var d = Magnitudes(missed) + Rounding.MachineEpsilon<T>() * sizes;
        var error = Conditioning.LargestError(d, Substitute, SubstituteTransposed);
        if (Conditioning.IsTooUncertain(error, LargestMagnitude(x)))
            throw new CalculationException(Conditioning.TooUncertain);

        return x;
    }

    /// <summary>
    /// Solve, but it does not correct x, or ask how far rounding can move it. It is for a caller that only needs the
    /// size of x.
    /// </summary>
    internal Vector<T> SolveUnchecked(Vector<T> b) => Substitute(b);

    private Vector<T> Substitute(Vector<T> b)
    {
        // do to b what Factorize did to the rows, in the same order
        var x = Vector<T>.From(b.AsSpan());
        for (var k = 0; k < x.Length; k++)
        {
            (x[k], x[_swaps[k]]) = (x[_swaps[k]], x[k]);
            for (var i = k + 1; i <= LastRow(k); i++)
            {
                x[i] -= _lu[i, k] * x[k];
            }
        }

        // then solve U * x = b from the bottom up: x_i = (b_i - sum_{j>i}(U_{i,j} * x_j)) / U_{i,i}
        for (var i = x.Length - 1; i >= 0; i--)
        {
            var rest = _lu.RowFrom(i, i + 1);
            x[i] = (x[i] - TensorPrimitives.Dot(rest, x.AsSpan().Slice(i + 1, rest.Length))) / _lu[i, i];
        }

        return x;
    }

    /// <summary>Finds x where A^T * x = b.</summary>
    private Vector<T> SubstituteTransposed(Vector<T> b)
    {
        // the transpose of a product has its factors in the opposite order, so first solve U^T * x = b from the top
        // row i of U is column i of U^T, so once x_i is known, take its terms from the equations that are left
        var x = Vector<T>.From(b.AsSpan());
        for (var i = 0; i < x.Length; i++)
        {
            x[i] /= _lu[i, i];
            for (var j = i + 1; j <= _lu.LastColumn(i); j++)
            {
                x[j] -= _lu[i, j] * x[i];
            }
        }

        // then the transposes of the steps of elimination, from the last to the first
        for (var k = x.Length - 1; k >= 0; k--)
        {
            for (var i = k + 1; i <= LastRow(k); i++)
            {
                x[k] -= _lu[i, k] * x[i];
            }

            (x[k], x[_swaps[k]]) = (x[_swaps[k]], x[k]);
        }

        return x;
    }

    /// <summary>The last row that contained unknown k when it was eliminated.</summary>
    private int LastRow(int k) => Math.Min(k + _lu.Below, _lu.Rows - 1);

    /// <summary>Finds the row with the largest entry in column k, ignoring its sign, to keep the most digits.</summary>
    private static int FindPivot(BandedMatrix<T> lu, int k, int last)
    {
        var best = k;
        for (var i = k + 1; i <= last; i++)
        {
            if (T.Abs(lu[i, k]) > T.Abs(lu[best, k])) best = i;
        }

        return best;
    }

    /// <summary>
    /// Swaps what is left of row k with a row below it. The multiples on their left stay in place, because further down
    /// some of them would be outside the band.
    /// </summary>
    private static void SwapRows(BandedMatrix<T> matrix, int k, int other)
    {
        if (other == k) return;

        for (var j = k; j <= matrix.LastColumn(k); j++)
        {
            (matrix[k, j], matrix[other, j]) = (matrix[other, j], matrix[k, j]);
        }
    }

    /// <summary>Takes a multiple of row k from another row, so that unknown k disappears from it.</summary>
    private static void Eliminate(BandedMatrix<T> lu, BandedMatrix<T> taken, int k, int other)
    {
        var multiple = lu[other, k] / lu[k, k];
        var pivotRest = lu.RowFrom(k, k + 1);
        var otherRest = lu.RowFrom(other, k + 1);
        var takenRest = taken.RowFrom(other, k + 1);
        for (var j = 0; j < pivotRest.Length; j++)
        {
            var part = multiple * pivotRest[j];
            otherRest[j] -= part;
            takenRest[j] += T.Abs(part);
        }

        // entry k is now 0, so its place is free to hold the multiple
        lu[other, k] = multiple;
    }

    /// <summary>A copy that has room for this many diagonals above the main one.</summary>
    private static BandedMatrix<T> Copy(BandedMatrix<T> a, int above) =>
        BandedMatrix<T>.Create(a.Rows, a.Below, above, (i, j) => a[i, j]);

    private static BandedMatrix<T> Magnitudes(BandedMatrix<T> a) =>
        BandedMatrix<T>.Create(a.Rows, a.Below, a.Above, (i, j) => T.Abs(a[i, j]));

    private static Vector<T> Magnitudes(Vector<T> v) => Vector<T>.Create(v.Length, i => T.Abs(v[i]));
}
