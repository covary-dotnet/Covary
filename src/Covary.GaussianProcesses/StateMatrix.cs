using System.Runtime.CompilerServices;

namespace Covary.GaussianProcesses;

/// <summary>
/// A matrix or a column of at most 3 by 3, for the state of a curve. Fitting makes several for each observation, so it
/// holds its numbers itself, and does not leave an array behind for each as Matrix does.
/// </summary>
internal struct StateMatrix(int rows, int columns)
{
    private Numbers _values;

    public readonly int Rows => rows;
    public readonly int Columns => columns;

    public double this[int row, int column]
    {
        readonly get => _values[row * columns + column];
        set => _values[row * columns + column] = value;
    }

    public static StateMatrix Identity(int size)
    {
        var identity = new StateMatrix(size, size);
        for (var i = 0; i < size; i++) identity[i, i] = 1;

        return identity;
    }

    public static StateMatrix operator *(in StateMatrix a, in StateMatrix b)
    {
        var product = new StateMatrix(a.Rows, b.Columns);
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j < b.Columns; j++)
            {
                var sum = 0.0;
                for (var k = 0; k < a.Columns; k++) sum += a[i, k] * b[k, j];
                product[i, j] = sum;
            }
        }

        return product;
    }

    public static StateMatrix operator *(double scale, StateMatrix a)
    {
        for (var i = 0; i < a.Rows * a.Columns; i++) a._values[i] *= scale;

        return a;
    }

    public static StateMatrix operator +(StateMatrix a, in StateMatrix b)
    {
        for (var i = 0; i < a.Rows * a.Columns; i++) a._values[i] += b._values[i];

        return a;
    }

    public static StateMatrix operator -(StateMatrix a, StateMatrix b) => a + -1 * b;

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
        for (var i = 0; i < a.Rows * a.Columns; i++) sum += a._values[i] * b._values[i];

        return sum;
    }

    /// <summary>
    /// (A^-1 + B)^-1. If A is the covariance of a state, and B the precision (the inverse of a covariance) with which
    /// new observations know it, this is the covariance that is left.
    /// </summary>
    public static StateMatrix Condition(in StateMatrix a, in StateMatrix b)
    {
        // for one number it is a / (1 + a * b). With A = C * C^T it is C * (I + C^T * B * C)^-1 * C^T
        // let L * L^T = I + C^T * B * C, and solve L * W = C^T. Then it is W^T * W
        // that is a sum of squares, so no digits are lost, and A needs no inverse. On paper A - A * (A + B^-1)^-1 * A
        // is the same, but if B is large, that is the difference of two nearly equal numbers
        var c = Root(a);
        var w = c.Transpose();
        var l = Root(Identity(a.Rows) + w * b * c);
        for (var i = 0; i < w.Rows; i++)
        {
            for (var j = 0; j < w.Columns; j++)
            {
                var left = w[i, j];
                for (var k = 0; k < i; k++) left -= l[i, k] * w[k, j];
                w[i, j] = left / l[i, i];
            }
        }

        return w.Transpose() * w;
    }

    /// <summary>The Cholesky factor, with a column of zeros for a number that those before it decide.</summary>
    private static StateMatrix Root(in StateMatrix a)
    {
        var root = new StateMatrix(a.Rows, a.Rows);
        for (var j = 0; j < a.Rows; j++)
        {
            for (var i = j; i < a.Rows; i++)
            {
                var left = a[i, j];
                for (var k = 0; k < j; k++) left -= root[i, k] * root[j, k];

                // what is left of a variance once the numbers before are known. Below 1e-15 of it, that is rounding
                if (i == j && left <= 1e-15 * a[j, j]) break;

                root[i, j] = i == j ? Math.Sqrt(left) : left / root[j, j];
            }
        }

        return root;
    }

    [InlineArray(9)]
    private struct Numbers
    {
        private double _first;
    }
}
