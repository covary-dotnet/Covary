using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// A matrix that stores only the entries it is given, for a large matrix where most are 0. It cannot be changed once
/// made.
/// </summary>
/// <remarks>
/// A matrix of 90,000 by 90,000 with 5 entries in each row takes about 6 MB, and 65 GB as a Matrix of double. Solve
/// equations with <see cref="SparseCholesky{T}"/> if it is symmetric and positive definite, and with
/// <see cref="SparseLu{T}"/> if not. For a small one, use the factorisations of <c>ToMatrix()</c>.
/// </remarks>
public sealed class SparseMatrix<T> where T : INumberBase<T>
{
    // the rows one after another, left to right, which is called compressed sparse row storage (CSR)
    //
    // [ 5 0 0 ]    _values      5  1  2  3
    // [ 0 0 0 ]    _columns     0  0  2  1       the column of each value
    // [ 1 0 2 ]    _rowStarts   0  1  1  3  4    row i goes from _rowStarts[i] to just before _rowStarts[i + 1]
    // [ 0 3 0 ]
    //
    // row 2 goes from 1 to just before 3, so it holds 1 in column 0 and 2 in column 2. Row 1 is empty: from 1 to 1
    private readonly T[] _values;
    private readonly int[] _columns;
    private readonly int[] _rowStarts;

    private SparseMatrix(int columns, T[] values, int[] valueColumns, int[] rowStarts)
    {
        Columns = columns;
        _values = values;
        _columns = valueColumns;
        _rowStarts = rowStarts;
    }

    /// <summary>The number of rows.</summary>
    public int Rows => _rowStarts.Length - 1;

    /// <summary>The number of columns.</summary>
    public int Columns { get; }

    /// <summary>One entry, which is 0 if it is not stored. Takes a binary search in its row.</summary>
    public T this[int row, int column]
    {
        get
        {
            if (!IsInside(row, column, Rows, Columns))
                throw new IndexOutOfRangeException(OutsideMessage(row, column, Rows, Columns));

            var start = _rowStarts[row];
            var index = Array.BinarySearch(_columns, start, _rowStarts[row + 1] - start, column);
            return index >= 0 ? _values[index] : T.Zero;
        }
    }

    /// <summary>The entries that are stored, row by row and from left to right. Everything else is 0.</summary>
    public IEnumerable<(int Row, int Column, T Value)> Entries
    {
        get
        {
            for (var row = 0; row < Rows; row++)
            {
                for (var k = _rowStarts[row]; k < _rowStarts[row + 1]; k++)
                {
                    yield return (row, _columns[k], _values[k]);
                }
            }
        }
    }

    /// <summary>
    /// Builds a matrix from its entries, in any order. Entries at the same place are added up, so <c>a.Entries</c>
    /// followed by <c>b.Entries</c> gives $a + b$.
    /// </summary>
    /// <exception cref="ArgumentException">An entry is outside the matrix.</exception>
    public static SparseMatrix<T> Create(int rows, int columns, IEnumerable<(int Row, int Column, T Value)> entries)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        ArgumentNullException.ThrowIfNull(entries);

        var values = new List<T>();
        var valueColumns = new List<int>();
        var rowStarts = new int[rows + 1];

        var last = (Row: -1, Column: -1);
        foreach (var (row, column, value) in entries.OrderBy(entry => entry.Row).ThenBy(entry => entry.Column))
        {
            if (!IsInside(row, column, rows, columns))
                throw new ArgumentException(
                    $"{OutsideMessage(row, column, rows, columns)}. Both are counted from 0", nameof(entries));

            if ((row, column) == last)
            {
                values[^1] += value;
                continue;
            }

            values.Add(value);
            valueColumns.Add(column);
            rowStarts[row + 1]++;
            last = (row, column);
        }

        // so far rowStarts[i + 1] is the length of row i. Row i + 1 starts where row i ends, so add them up
        for (var i = 0; i < rows; i++)
        {
            rowStarts[i + 1] += rowStarts[i];
        }

        return new SparseMatrix<T>(columns, [.. values], [.. valueColumns], rowStarts);
    }

    /// <summary>Swaps rows and columns, in a new matrix. Complex values are not conjugated.</summary>
    public SparseMatrix<T> Transpose() =>
        Create(Columns, Rows, Entries.Select(entry => (entry.Column, entry.Row, entry.Value)));

    /// <summary>The entries where row and column are equal. The matrix does not have to be square.</summary>
    public Vector<T> Diagonal() => Vector<T>.Create(Math.Min(Rows, Columns), i => this[i, i]);

    /// <summary>The same matrix with every 0 stored.</summary>
    public Matrix<T> ToMatrix()
    {
        var result = new Matrix<T>(Rows, Columns);
        foreach (var (row, column, value) in Entries)
        {
            result[row, column] = value;
        }

        return result;
    }

    /// <summary>The time grows with the number of entries, and not with rows times columns.</summary>
    public static Vector<T> operator *(SparseMatrix<T> matrix, Vector<T> vector)
    {
        if (matrix.Columns != vector.Length)
            throw new ArgumentException(
                $"Vector must have {matrix.Columns} values, one for each column of the matrix, but has " +
                $"{vector.Length}");

        // result_i = sum_j(a_{i,j} * v_j), and only the stored entries add anything
        var result = new Vector<T>(matrix.Rows);
        for (var row = 0; row < matrix.Rows; row++)
        {
            var sum = T.Zero;
            for (var k = matrix._rowStarts[row]; k < matrix._rowStarts[row + 1]; k++)
            {
                sum += matrix._values[k] * vector[matrix._columns[k]];
            }

            result[row] = sum;
        }

        return result;
    }

    /// <summary>Its size, and how many entries it stores, as text.</summary>
    public override string ToString() => $"({Rows} by {Columns}, with {_values.Length} entries stored)";

    private static bool IsInside(int row, int column, int rows, int columns) =>
        row >= 0 && row < rows && column >= 0 && column < columns;

    private static string OutsideMessage(int row, int column, int rows, int columns) =>
        $"Row {row}, column {column} is outside a matrix with {rows} rows and {columns} columns";
}
