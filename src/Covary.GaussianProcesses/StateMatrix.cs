using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace Covary.GaussianProcesses;

/// <summary>
/// A small matrix or column, for the state of a curve. Fitting makes several for each observation, so up to 3 by 3, as
/// for one Matern kernel, it holds its numbers itself, and does not leave an array behind for each as Matrix does.
/// </summary>
/// <remarks>Copies of a larger one share their numbers, so change only a matrix that you have just made.</remarks>
internal struct StateMatrix(int rows, int columns)
{
    private const int Few = 9;

    private readonly double[]? _many = rows * columns > Few ? new double[rows * columns] : null;
    private Numbers _few;

    public readonly int Rows => rows;
    public readonly int Columns => columns;

    public double this[int row, int column]
    {
        readonly get => Entries[row * columns + column];
        set => WritableEntries[row * columns + column] = value;
    }

    [UnscopedRef] private readonly ReadOnlySpan<double> Entries => _many is null ? _few : _many;
    [UnscopedRef] private Span<double> WritableEntries => _many is null ? _few : _many;

    public static StateMatrix Identity(int size)
    {
        var identity = new StateMatrix(size, size);
        for (var i = 0; i < size; i++) identity[i, i] = 1;

        return identity;
    }

    /// <summary>Two square matrices on the diagonal of a larger one, with zeros beside them.</summary>
    public static StateMatrix Blocks(in StateMatrix a, in StateMatrix b)
    {
        var blocks = new StateMatrix(a.Rows + b.Rows, a.Rows + b.Rows);
        for (var i = 0; i < blocks.Rows; i++)
        {
            var (block, start) = i < a.Rows ? (a, 0) : (b, a.Rows);
            for (var j = 0; j < block.Rows; j++) blocks[i, start + j] = block[i - start, j];
        }

        return blocks;
    }

    /// <summary>One of those again: the square block whose first row and column are at the start.</summary>
    public readonly StateMatrix Block(int start, int size)
    {
        var block = new StateMatrix(size, size);
        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j < size; j++) block[i, j] = this[start + i, start + j];
        }

        return block;
    }

    public static StateMatrix operator *(in StateMatrix a, in StateMatrix b)
    {
        // row i of the product is sum_k(a_{i,k} * row k of b). Independent curves have many a_{i,k} = 0
        var product = new StateMatrix(a.Rows, b.Columns);
        for (var i = 0; i < a.Rows; i++)
        {
            var row = product.WritableEntries.Slice(i * b.Columns, b.Columns);
            for (var k = 0; k < a.Columns; k++)
            {
                var factor = a[i, k];
                if (factor == 0) continue;

                var other = b.Entries.Slice(k * b.Columns, b.Columns);
                for (var j = 0; j < row.Length; j++) row[j] += factor * other[j];
            }
        }

        return product;
    }

    public static StateMatrix operator *(double scale, in StateMatrix a)
    {
        var product = new StateMatrix(a.Rows, a.Columns);
        for (var i = 0; i < a.Rows * a.Columns; i++) product.WritableEntries[i] = scale * a.Entries[i];

        return product;
    }

    public static StateMatrix operator +(in StateMatrix a, in StateMatrix b)
    {
        var sum = new StateMatrix(a.Rows, a.Columns);
        for (var i = 0; i < a.Rows * a.Columns; i++) sum.WritableEntries[i] = a.Entries[i] + b.Entries[i];

        return sum;
    }

    public static StateMatrix operator -(in StateMatrix a, in StateMatrix b) => a + -1 * b;

    public readonly StateMatrix Transpose()
    {
        var transpose = new StateMatrix(columns, rows);
        for (var i = 0; i < rows; i++)
        {
            for (var j = 0; j < columns; j++) transpose[j, i] = this[i, j];
        }

        return transpose;
    }

    /// <summary>One column, as a matrix with that column alone.</summary>
    public readonly StateMatrix Column(int j)
    {
        var column = new StateMatrix(rows, 1);
        for (var i = 0; i < rows; i++) column[i, 0] = this[i, j];

        return column;
    }

    /// <summary>sum_{i,j}(A_{i,j} * B_{i,j})</summary>
    public static double Dot(in StateMatrix a, in StateMatrix b)
    {
        var sum = 0.0;
        for (var i = 0; i < a.Rows * a.Columns; i++) sum += a.Entries[i] * b.Entries[i];

        return sum;
    }

    /// <summary>
    /// (A^-1 + B)^-1. If A is the covariance of a state, and B the precision (the inverse of a covariance) with which
    /// new observations know it, this is the covariance that is left.
    /// </summary>
    public static StateMatrix Condition(in StateMatrix a, in StateMatrix b) => Square(RootOfCondition(a, b));

    /// <summary>A matrix whose Square is Condition(a, b).</summary>
    public static StateMatrix RootOfCondition(in StateMatrix a, in StateMatrix b)
    {
        // for one number it is a / (1 + a * b). With A = C * C^T it is C * M^-1 * C^T, where M = I + C^T * B * C
        // let L * L^T = M, and solve L * W = C^T. Then it is W^T * W. Eliminating M as Gauss does, with C^T beside it,
        // turns C^T into W, once each row is divided by the root of its pivot
        // that is a sum of squares, so no digits are lost, and A needs no inverse. On paper A - A * (A + B^-1)^-1 * A
        // is the same, but if B is large, that is the difference of two nearly equal numbers
        var c = Root(a);
        var w = c.Transpose();
        var m = Identity(a.Rows) + w * b * c;
        for (var k = 0; k < a.Rows; k++)
        {
            for (var i = k + 1; i < a.Rows; i++)
            {
                var factor = m[i, k] / m[k, k];
                for (var j = k; j < a.Rows; j++) m[i, j] -= factor * m[k, j];
                for (var j = 0; j < a.Rows; j++) w[i, j] -= factor * w[k, j];
            }

            for (var j = 0; j < a.Rows; j++) w[k, j] /= Math.Sqrt(m[k, k]);
        }

        return w.Transpose();
    }

    /// <summary>A * A^T</summary>
    public static StateMatrix Square(in StateMatrix a) => a * a.Transpose();

    /// <summary>A matrix C with C * C^T = A, from a Cholesky factorisation with pivoting.</summary>
    private static StateMatrix Root(in StateMatrix a)
    {
        // each step takes one number of the state as known, and left is the variance that the others still have
        // take the one with the largest share left. If that is below 1e-15, all that is left is rounding. In a fixed
        // order, one with that little left could still decide root(1e-15) = 3e-8 of a later one
        Span<double> left = stackalloc double[a.Rows];
        for (var i = 0; i < a.Rows; i++) left[i] = a[i, i];

        var root = new StateMatrix(a.Rows, a.Rows);
        Span<bool> isTaken = stackalloc bool[a.Rows];
        for (var k = 0; k < a.Rows; k++)
        {
            var (pivot, share) = (0, 0.0);
            for (var i = 0; i < a.Rows; i++)
            {
                if (!isTaken[i] && left[i] > share * a[i, i]) (pivot, share) = (i, left[i] / a[i, i]);
            }

            if (share <= 1e-15) break;

            var deviation = Math.Sqrt(left[pivot]);
            root[pivot, k] = deviation;
            isTaken[pivot] = true;
            for (var i = 0; i < a.Rows; i++)
            {
                if (isTaken[i]) continue;

                var sum = a[i, pivot];
                for (var j = 0; j < k; j++) sum -= root[i, j] * root[pivot, j];
                root[i, k] = sum / deviation;
                left[i] -= root[i, k] * root[i, k];
            }
        }

        return root;
    }

    [InlineArray(Few)]
    private struct Numbers
    {
        private double _first;
    }
}
