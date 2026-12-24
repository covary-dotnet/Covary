using System.ComponentModel;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>A matrix of numbers, such as double or Complex, to add, multiply and transpose.</summary>
/// <typeparam name="T">
/// Use Half to store numbers, and float or double to calculate. As in <see cref="Vector{T}"/>, long sums in Half are
/// wrong, and every product and factorisation of a large matrix has them.
/// </typeparam>
/// <param name="rows">The number of rows.</param>
/// <param name="columns">The number of columns. Every entry starts at 0.</param>
/// <remarks>
/// foreach gives a copy of each row, so changing the copy does not change the matrix.
/// <para>
/// As with arrays, <c>a == b</c> is false for two matrices with the same numbers. To compare them, see whether their
/// distance, <c>(a - b).FrobeniusNorm</c>, is small enough.
/// </para>
/// </remarks>
[CollectionBuilder(typeof(MatrixOperations), nameof(MatrixOperations.CreateMatrix))]
public sealed class Matrix<T>(int rows, int columns) where T : INumberBase<T>
{
    private readonly T[] _values = new T[EntryCount(rows, columns)];

    /// <summary>The number of rows.</summary>
    public int Rows => rows;

    /// <summary>The number of columns.</summary>
    public int Columns => columns;

    /// <summary>One entry, with its row and its column counted from 0.</summary>
    public T this[int row, int column]
    {
        get => _values[Index(row, column)];
        set => _values[Index(row, column)] = value;
    }

    /// <summary>The matrix's own storage and not a copy, so later changes to the matrix show in the span.</summary>
    public ReadOnlySpan<T> Row(int row) => WritableRow(row);

    internal Span<T> WritableRow(int row)
    {
        if ((uint)row >= (uint)rows) throw new ArgumentOutOfRangeException(nameof(row), OutsideRows(row));

        return _values.AsSpan(row * columns, columns);
    }

    /// <summary>What foreach calls. It gives a copy of each row, from top to bottom.</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    public IEnumerator<T[]> GetEnumerator()
    {
        for (var i = 0; i < Rows; i++)
        {
            yield return Row(i).ToArray();
        }
    }

    /// <summary>Builds a matrix by working out each entry from its row and column.</summary>
    public static Matrix<T> Create(int rows, int columns, Func<int, int, T> entry)
    {
        var result = new Matrix<T>(rows, columns);

        for (var i = 0; i < rows; i++)
        {
            for (var j = 0; j < columns; j++)
            {
                result[i, j] = entry(i, j);
            }
        }

        return result;
    }

    /// <summary>
    /// Builds a matrix where $(i, j)$ and $(j, i)$ are equal. Asks for each pair once, with $j$ at most $i$.
    /// </summary>
    public static Matrix<T> CreateSymmetric(int size, Func<int, int, T> entry)
    {
        var result = new Matrix<T>(size, size);

        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                result[i, j] = entry(i, j);
                result[j, i] = result[i, j];
            }
        }

        return result;
    }

    /// <summary>
    /// Builds a matrix from its rows. <c>From([[2, 1], [1, 3]])</c> has 2 and 1 in its top row, and so has
    /// <c>Matrix&lt;double&gt; a = [[2, 1], [1, 3]]</c>.
    /// </summary>
    public static Matrix<T> From(ReadOnlySpan<T[]> rows)
    {
        var result = new Matrix<T>(rows.Length, rows.IsEmpty ? 0 : rows[0].Length);

        for (var i = 0; i < rows.Length; i++)
        {
            if (rows[i].Length != result.Columns)
                throw new ArgumentException(
                    $"Row {i} has {rows[i].Length} values, but row 0 has {result.Columns}", nameof(rows));

            rows[i].CopyTo(result.WritableRow(i));
        }

        return result;
    }

    /// <summary>
    /// Builds a table from its columns, such as an array of areas and one of ages. Each row is then one house.
    /// </summary>
    public static Matrix<T> FromColumns(params ReadOnlySpan<T[]> columns)
    {
        for (var j = 0; j < columns.Length; j++)
        {
            if (columns[j] is null) throw new ArgumentException($"Column {j} is null", nameof(columns));
        }

        var result = new Matrix<T>(columns.IsEmpty ? 0 : columns[0].Length, columns.Length);

        for (var j = 0; j < columns.Length; j++)
        {
            if (columns[j].Length != result.Rows)
                throw new ArgumentException(
                    $"Column {j} has {columns[j].Length} values, but column 0 has {result.Rows}", nameof(columns));

            for (var i = 0; i < result.Rows; i++)
            {
                result[i, j] = columns[j][i];
            }
        }

        return result;
    }

    /// <summary>The square matrix with 1 on the diagonal and 0 elsewhere, so $IA = A$.</summary>
    public static Matrix<T> Identity(int size)
    {
        var result = new Matrix<T>(size, size);

        for (var i = 0; i < size; i++)
        {
            result[i, i] = T.One;
        }

        return result;
    }

    /// <summary>A new matrix with the same entries, so changing one does not change the other.</summary>
    public Matrix<T> Copy()
    {
        var result = new Matrix<T>(Rows, Columns);
        _values.CopyTo(result._values, 0);
        return result;
    }

    /// <summary>Swaps rows and columns, in a new matrix. Complex values are not conjugated.</summary>
    public Matrix<T> Transpose() => Create(columns, rows, (i, j) => this[j, i]);

    /// <summary>Multiplies entry by entry, also called the Hadamard product. For the matrix product, use *.</summary>
    public Matrix<T> PointwiseMultiply(Matrix<T> other)
    {
        CheckSameSize(other);

        var result = new Matrix<T>(Rows, Columns);
        Entries.Multiply(_values, other._values, result._values);
        return result;
    }

    /// <summary>
    /// Multiplies row $i$ by <c>factors[i]</c>. This is $DA$, where $D$ has the factors on its diagonal and 0
    /// elsewhere.
    /// </summary>
    public Matrix<T> ScaleRows(ReadOnlySpan<T> factors)
    {
        if (factors.Length != Rows)
            throw new ArgumentException(
                $"Expected {Rows} factors, one for each row, but got {factors.Length}", nameof(factors));

        var result = new Matrix<T>(Rows, Columns);
        for (var i = 0; i < Rows; i++)
        {
            Entries.Multiply(Row(i), factors[i], result.WritableRow(i));
        }

        return result;
    }

    /// <summary>The entries where row and column are equal. The matrix does not have to be square.</summary>
    public Vector<T> Diagonal() => Vector<T>.Create(Math.Min(Rows, Columns), i => this[i, i]);

    /// <summary>A copy of one column, from top to bottom.</summary>
    public Vector<T> Column(int column)
    {
        if ((uint)column >= (uint)columns)
            throw new ArgumentOutOfRangeException(nameof(column), OutsideColumns(column));

        return Vector<T>.Create(Rows, i => this[i, column]);
    }

    /// <summary>The sum of the diagonal of a square matrix.</summary>
    public T Trace()
    {
        if (Rows != Columns)
            throw new InvalidOperationException($"Matrix must be square, but is {Rows} by {Columns}");

        var sum = T.Zero;
        for (var i = 0; i < Rows; i++)
        {
            sum += this[i, i];
        }

        return sum;
    }

    // ----- operator overloads ------

    /// <summary>The matrix times the vector, with one entry for each row.</summary>
    public static Vector<T> operator *(Matrix<T> matrix, Vector<T> vector)
    {
        if (matrix.Columns != vector.Length)
            throw new ArgumentException(
                $"Vector must have {matrix.Columns} values, one for each column of the matrix, but has " +
                $"{vector.Length}");

        var result = new Vector<T>(matrix.Rows);
        for (var i = 0; i < matrix.Rows; i++)
        {
            result[i] = Vector<T>.Dot(matrix.Row(i), vector.AsSpan());
        }

        return result;
    }

    /// <summary>The sum, entry by entry.</summary>
    public static Matrix<T> operator +(Matrix<T> first, Matrix<T> second)
    {
        first.CheckSameSize(second);

        var result = new Matrix<T>(first.Rows, first.Columns);
        Entries.Add(first._values, second._values, result._values);
        return result;
    }

    /// <summary>The difference, entry by entry.</summary>
    public static Matrix<T> operator -(Matrix<T> first, Matrix<T> second)
    {
        first.CheckSameSize(second);

        var result = new Matrix<T>(first.Rows, first.Columns);
        Entries.Subtract(first._values, second._values, result._values);
        return result;
    }

    /// <summary>
    /// Multiplies two matrices (matrix multiplication). Entry $(i, j)$ is row $i$ of the first times column $j$ of the
    /// second.
    /// </summary>
    public static Matrix<T> operator *(Matrix<T> first, Matrix<T> second)
    {
        if (first.Columns != second.Rows)
            throw new ArgumentException(
                $"Second matrix must have {first.Columns} rows, one for each column of the first, but has " +
                $"{second.Rows}");

        var result = new Matrix<T>(first.Rows, second.Columns);

        // result_{i,j} = sum_k(first_{i,k} * second_{k,j})
        // j is handled a whole row at a time, so row i adds up multiples of the rows of second
        for (var i = 0; i < first.Rows; i++)
        {
            var row = result.WritableRow(i);
            for (var k = 0; k < first.Columns; k++)
            {
                Entries.MultiplyAdd(second.Row(k), first[i, k], row, row);
            }
        }

        return result;
    }

    /// <summary>Every entry with its sign changed.</summary>
    public static Matrix<T> operator -(Matrix<T> matrix)
    {
        var result = new Matrix<T>(matrix.Rows, matrix.Columns);
        Entries.Negate(matrix._values, result._values);
        return result;
    }

    /// <summary>Every entry times the number.</summary>
    public static Matrix<T> operator *(Matrix<T> matrix, T scalar)
    {
        var result = new Matrix<T>(matrix.Rows, matrix.Columns);
        Entries.Multiply(matrix._values, scalar, result._values);
        return result;
    }

    /// <summary>Every entry times the number.</summary>
    public static Matrix<T> operator *(T scalar, Matrix<T> matrix) => matrix * scalar;

    /// <summary>Every entry divided by the number.</summary>
    public static Matrix<T> operator /(Matrix<T> matrix, T scalar)
    {
        var result = new Matrix<T>(matrix.Rows, matrix.Columns);
        Entries.Divide(matrix._values, scalar, result._values);
        return result;
    }

    // ----- text ------

    /// <summary>
    /// One line for each row, with the entries to 6 digits, and most whole numbers in full. Above 10 rows or columns it
    /// shows the corners and the size. It is for people to read, and can change, so do not parse it.
    /// </summary>
    public override string ToString()
    {
        const int limit = 10;
        var size = $"({Rows} by {Columns})";
        if (_values.Length == 0) return size;

        var shownRows = NumberText.IndicesToShow(Rows, limit);
        var shownColumns = NumberText.IndicesToShow(Columns, limit)
            .Select(column => AlignRight(shownRows.Select(row => TextAt(row, column))))
            .ToArray();
        var lines = shownRows.Select((_, i) => string.Join("  ", shownColumns.Select(column => column[i])));

        return string.Join("\n", Rows > limit || Columns > limit ? lines.Append(size) : lines);
    }

    private string TextAt(int? row, int? column) =>
        row is { } i && column is { } j ? NumberText.Format(this[i, j]) : "...";

    private static string[] AlignRight(IEnumerable<string> texts)
    {
        var column = texts.ToArray();
        var width = column.Max(text => text.Length);

        return [.. column.Select(text => text.PadLeft(width))];
    }

    private int Index(int row, int column)
    {
        // the array only checks the final index. A column past the end lands inside the next row,
        // and row * columns can overflow back into range. As a uint, a negative number is too large
        if ((uint)row >= (uint)rows) throw new IndexOutOfRangeException(OutsideRows(row));
        if ((uint)column >= (uint)columns) throw new IndexOutOfRangeException(OutsideColumns(column));

        return row * columns + column;
    }

    // kept out of the methods above, so they stay small enough to inline
    private string OutsideRows(int row) => $"Row {row} is outside a matrix with {rows} rows";

    private string OutsideColumns(int column) => $"Column {column} is outside a matrix with {columns} columns";

    private static int EntryCount(int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);

        return checked(rows * columns);
    }

    private void CheckSameSize(Matrix<T> other)
    {
        if (Rows != other.Rows || Columns != other.Columns)
            throw new ArgumentException(
                $"Matrices must be the same size, but are {Rows} by {Columns} and {other.Rows} by {other.Columns}");
    }
}
