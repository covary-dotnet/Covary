using System.Numerics;
using System.Numerics.Tensors;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// A square matrix that stores only a band around its diagonal, for equations where each unknown touches only its
/// neighbours. Everywhere else it is 0.
/// </summary>
/// <remarks>
/// With 100,000 rows and one diagonal on each side of the main one, it takes 2.4 MB, and 80 GB as a Matrix of double.
/// Solve equations with <see cref="BandedLu{T}"/>.
/// </remarks>
/// <param name="size">The number of rows, and of columns.</param>
/// <param name="below">How many diagonals to store below the main one.</param>
/// <param name="above">How many diagonals to store above the main one.</param>
public sealed class BandedMatrix<T>(int size, int below, int above) where T : INumberBase<T>
{
    // one row for each row, moved so that the main diagonal is a column. Here below is 1 and above is 2
    //
    // [ 1 2 3 0 0 ]        . 1 2 3
    // [ 4 5 6 7 0 ]        4 5 6 7
    // [ 0 8 9 1 2 ]        8 9 1 2
    // [ 0 0 3 4 5 ]        3 4 5 .
    // [ 0 0 0 6 7 ]        6 7 . .
    private readonly T[] _values = new T[EntryCount(size, below, above)];

    /// <summary>The number of rows.</summary>
    public int Rows => size;

    /// <summary>The number of columns, which is the same as the rows.</summary>
    public int Columns => size;

    /// <summary>The number of diagonals stored below the main one.</summary>
    public int Below => below;

    /// <summary>The number of diagonals stored above the main one.</summary>
    public int Above => above;

    /// <summary>One entry. Outside the band it is 0, and cannot be set.</summary>
    public T this[int row, int column]
    {
        get => IsInBand(row, column) ? _values[Index(row, column)] : T.Zero;
        set
        {
            if (!IsInBand(row, column)) throw new IndexOutOfRangeException(OutsideBand(row, column));

            _values[Index(row, column)] = value;
        }
    }

    /// <summary>
    /// Builds a matrix by working out each entry of the band from its row and column. It does not ask for the others,
    /// which are all 0, so below and above have to cover every entry that is not.
    /// </summary>
    /// <remarks>If below and above are swapped, a diagonal is left out without an error.</remarks>
    public static BandedMatrix<T> Create(int size, int below, int above, Func<int, int, T> entry)
    {
        var result = new BandedMatrix<T>(size, below, above);

        for (var i = 0; i < size; i++)
        {
            for (var j = result.FirstColumn(i); j <= result.LastColumn(i); j++)
            {
                result[i, j] = entry(i, j);
            }
        }

        return result;
    }

    /// <summary>The same matrix with every 0 stored.</summary>
    public Matrix<T> ToMatrix() => Matrix<T>.Create(size, size, (i, j) => this[i, j]);

    /// <summary>The time grows with the number of entries in the band, and not with the square of the size.</summary>
    public static Vector<T> operator *(BandedMatrix<T> matrix, Vector<T> vector)
    {
        if (matrix.Columns != vector.Length)
            throw new ArgumentException(
                $"Vector must have {matrix.Columns} values, one for each column of the matrix, but has " +
                $"{vector.Length}");

        // result_i = sum_j(a_{i,j} * v_j), and only the band adds anything
        return Vector<T>.Create(matrix.Rows, i =>
        {
            var first = matrix.FirstColumn(i);
            var row = matrix.RowFrom(i, first);

            return TensorPrimitives.Dot(row, vector.AsSpan().Slice(first, row.Length));
        });
    }

    /// <summary>Its size and its band, as text.</summary>
    public override string ToString() =>
        $"({size} by {size}, with a band of {below} below the diagonal and {above} above it)";

    /// <summary>The first column of the band in this row.</summary>
    internal int FirstColumn(int row) => Math.Max(row - below, 0);

    /// <summary>The last column of the band in this row.</summary>
    internal int LastColumn(int row) => Math.Min(row + above, size - 1);

    /// <summary>The band in this row from a column to its right end, which can be empty. Writing changes it.</summary>
    internal Span<T> RowFrom(int row, int column) =>
        _values.AsSpan(Index(row, column), LastColumn(row) - column + 1);

    private int Index(int row, int column) => row * (below + 1 + above) + column - row + below;

    private bool IsInBand(int row, int column)
    {
        if ((uint)row >= (uint)size || (uint)column >= (uint)size)
            throw new IndexOutOfRangeException(OutsideMatrix(row, column));

        return row - column <= below && column - row <= above;
    }

    // kept out of the methods above, so they stay small enough to inline
    private string OutsideMatrix(int row, int column) =>
        $"Row {row}, column {column} is outside a matrix with {size} rows and {size} columns";

    private string OutsideBand(int row, int column) =>
        $"Row {row}, column {column} is outside the band of {below} below the diagonal and {above} above it";

    private static int EntryCount(int size, int below, int above)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(size);
        ArgumentOutOfRangeException.ThrowIfNegative(below);
        ArgumentOutOfRangeException.ThrowIfNegative(above);

        return checked(size * (below + 1 + above));
    }
}
