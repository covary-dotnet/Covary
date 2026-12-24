using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class MatrixTests
{
    [Fact]
    public void Create_WhenGivenAnEntryFunction_ReturnsFilledMatrix()
    {
        var m = Matrix<double>.Create(2, 3, (i, j) => (10 * i) + j);

        AssertRows(m, [0, 1, 2], [10, 11, 12]);
    }

    [Fact]
    public void From_WhenGivenRows_KeepsTheirOrderAndCopiesThem()
    {
        int[] top = [1, 2, 3];
        var m = Matrix<int>.From([top, [4, 5, 6]]);
        top[0] = 99;

        AssertRows(m, [1, 2, 3], [4, 5, 6]);
    }

    [Fact]
    public void From_WhenThereAreNoRows_ReturnsAnEmptyMatrix()
    {
        var m = Matrix<int>.From([]);

        Assert.Equal((0, 0), (m.Rows, m.Columns));
    }

    [Fact]
    public void Brackets_WhenAMatrixIsExpected_MakeOneFromTheRows()
    {
        double[] top = [2, 1];
        Matrix<double> m = [top, [1, 3]];
        Matrix<double> taller = [.. m, [5, 6]];
        Matrix<double> empty = [];
        top[0] = 99;

        AssertRows(m, [2, 1], [1, 3]);
        AssertRows(taller, [2, 1], [1, 3], [5, 6]);
        Assert.Equal((0, 0), (empty.Rows, empty.Columns));
    }

    [Fact]
    public void Brackets_WhenAVectorOrAMatrixWouldDo_FollowTheirShape()
    {
        // [2 1; 1 3] * [1, 2] = [4, 7], and times I it stays as it is
        Matrix<double> m = [[2, 1], [1, 3]];
        Vector<double> product = m * [1, 2];

        Assert.Equal([4, 7], product.ToArray());
        AssertRows(m * [[1, 0], [0, 1]], [2, 1], [1, 3]);
    }

    [Fact]
    public void Brackets_WhenRowsHaveDifferentLengths_NameTheRow()
    {
        var error = Assert.Throws<ArgumentException>("rows", () =>
        {
            Matrix<double> m = [[1, 2], [3]];
        });

        Assert.StartsWith("Row 1 has 1 values, but row 0 has 2", error.Message);
    }

    [Fact]
    public void Foreach_WhenGivenAMatrix_VisitsACopyOfEachRowFromTheTop()
    {
        Matrix<double> m = [[1, 2, 3], [4, 5, 6]];

        var visited = new List<double[]>();
        foreach (var row in m)
        {
            visited.Add([.. row]);
            row[0] = 99;
        }

        Assert.Equal([[1, 2, 3], [4, 5, 6]], visited);
        AssertRows(m, [1, 2, 3], [4, 5, 6]);
    }

    [Fact]
    public void FromColumns_WhenGivenColumns_PutsThemSideBySideAndCopiesThem()
    {
        double[] areas = [50, 80, 120];
        double[] ages = [30, 5, 12];

        var table = Matrix<double>.FromColumns(areas, ages);
        areas[0] = 1000;

        // each row is one house
        AssertClose(Matrix<double>.From([[50, 30], [80, 5], [120, 12]]), table, 0);
    }

    [Fact]
    public void FromColumns_WhenLengthsDiffer_NamesTheColumn()
    {
        var error = Assert.Throws<ArgumentException>("columns", () => Matrix<double>.FromColumns([1, 2], [1, 2, 3]));

        Assert.Contains("Column 1 has 3 values, but column 0 has 2", error.Message);
    }

    [Fact]
    public void FromColumns_WhenAColumnIsNull_NamesIt()
    {
        double[]? ages = null;

        var error = Assert.Throws<ArgumentException>("columns", () => Matrix<double>.FromColumns([1, 2], ages!));

        Assert.Contains("Column 1 is null", error.Message);
    }

    [Fact]
    public void CreateSymmetric_WhenGivenAnEntryFunction_AsksForEachPairOnce()
    {
        var asked = new List<(int Row, int Col)>();

        var m = Matrix<int>.CreateSymmetric(3, (i, j) =>
        {
            asked.Add((i, j));
            return 10 * i + j;
        });

        AssertRows(m, [0, 10, 20], [10, 11, 21], [20, 21, 22]);
        Assert.Equal([(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)], asked);
    }

    [Fact]
    public void Identity_WhenMultipliedOnEitherSide_ReturnsSameMatrix()
    {
        var m = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);

        AssertRows(Matrix<int>.Identity(3), [1, 0, 0], [0, 1, 0], [0, 0, 1]);
        AssertRows(Matrix<int>.Identity(2) * m, [1, 2, 3], [4, 5, 6]);
        AssertRows(m * Matrix<int>.Identity(3), [1, 2, 3], [4, 5, 6]);
    }

    [Fact]
    public void Copy_WhenOriginalChanges_KeepsItsOwnEntries()
    {
        var m = Matrix<int>.From([[1, 2, 3], [4, 5, 6]]);

        var copy = m.Copy();
        m[0, 0] = 99;

        AssertRows(copy, [1, 2, 3], [4, 5, 6]);
    }

    [Fact]
    public void Transpose_WhenMatrixIsNotSquare_ReturnsSwappedRowsAndColumns()
    {
        var t = Matrix<double>.Create(2, 3, (i, j) => (10 * i) + j).Transpose();

        AssertRows(t, [0, 10], [1, 11], [2, 12]);
    }

    [Fact]
    public void Transpose_WhenAppliedToProduct_ReversesOrderOfTransposedFactors()
    {
        var a = Matrix<double>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var b = Matrix<double>.Create(3, 4, (i, j) => i - 2 * j);

        var transposed = (a * b).Transpose();

        Assert.Equal((4, 2), (transposed.Rows, transposed.Columns));
        AssertClose(b.Transpose() * a.Transpose(), transposed, 0);
    }

    [Theory]
    [InlineData(3, 3, new[] { 0, 11, 22 })]
    [InlineData(2, 3, new[] { 0, 11 })]
    [InlineData(3, 2, new[] { 0, 11 })]
    [InlineData(0, 2, new int[0])]
    public void Diagonal_WhenCalled_ReturnsEntriesWhereRowEqualsColumn(int rows, int columns, int[] expected)
    {
        var m = Matrix<int>.Create(rows, columns, (i, j) => (10 * i) + j);

        Assert.Equal(expected, m.Diagonal().AsSpan().ToArray());
    }

    [Fact]
    public void Column_WhenCalled_ReturnsACopyFromTopToBottom()
    {
        var m = Matrix<int>.Create(2, 3, (i, j) => (10 * i) + j);

        var column = m.Column(2);
        m[0, 2] = 99;

        Assert.Equal([2, 12], column.AsSpan().ToArray());
    }

    [Fact]
    public void Trace_WhenMatrixIsSquare_ReturnsSumOfDiagonal()
    {
        var m = Matrix<int>.Create(3, 3, (i, j) => (10 * i) + j);

        Assert.Equal(33, m.Trace());
        Assert.Equal(0, new Matrix<int>(0, 0).Trace());
    }

    [Fact]
    public void Trace_WhenRectangularFactorsAreSwapped_ReturnsSameSum()
    {
        var a = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var b = Matrix<int>.Create(3, 2, (i, j) => i - j);

        Assert.Equal((a * b).Trace(), (b * a).Trace());
    }

    [Theory]
    [InlineData(-1, 2)]
    [InlineData(2, -1)]
    [InlineData(-1, -1)]
    public void Constructor_WhenSizeIsNegative_ThrowsArgumentOutOfRangeException(int rows, int columns)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Matrix<double>(rows, columns));
    }

    [Fact]
    public void Constructor_WhenEntryCountOverflows_ThrowsOverflowException()
    {
        // 65536 * 65536 wraps around to 0
        Assert.Throws<OverflowException>(() => new Matrix<double>(65536, 65536));
    }

    [Theory]
    [InlineData(new[] { 3 })]
    [InlineData(new[] { 3, 4, 5 })]
    public void From_WhenRowsHaveDifferentLengths_NamesTheRow(int[] second)
    {
        var error = Assert.Throws<ArgumentException>("rows", () => Matrix<int>.From([[1, 2], second]));

        Assert.StartsWith($"Row 1 has {second.Length} values, but row 0 has 2", error.Message);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(1)]
    [InlineData(int.MinValue)]
    public void Row_WhenRowIsOutOfRange_ThrowsArgumentOutOfRangeException(int row)
    {
        var m = new Matrix<double>(1, 2);

        Assert.Throws<ArgumentOutOfRangeException>("row", () => m.Row(row).ToArray());
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(0, -1)]
    [InlineData(1, 3)]
    [InlineData(1, -1)]
    [InlineData(2, 0)]
    [InlineData(-1, 0)]
    public void Indexer_WhenRowOrColumnIsOutOfRange_ThrowsIndexOutOfRangeException(int row, int column)
    {
        var m = Matrix<double>.Create(2, 3, (i, j) => (10 * i) + j);

        Assert.Throws<IndexOutOfRangeException>(() => m[row, column]);
        Assert.Throws<IndexOutOfRangeException>(() => m[row, column] = 5);
        AssertRows(m, [0, 1, 2], [10, 11, 12]);
    }

    [Fact]
    public void Indexer_WhenRowOverflowsOntoFirstEntry_ThrowsIndexOutOfRangeException()
    {
        var m = new Matrix<double>(1, 2);

        // int.MinValue * 2 wraps around to 0
        Assert.Throws<IndexOutOfRangeException>(() => m[int.MinValue, 0]);
        Assert.Throws<IndexOutOfRangeException>(() => m[int.MinValue, 0] = 7);
        AssertRows(m, [0, 0]);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    public void Column_WhenColumnIsOutOfRange_ThrowsArgumentOutOfRangeException(int column)
    {
        var m = new Matrix<double>(1, 2);

        Assert.Throws<ArgumentOutOfRangeException>("column", () => m.Column(column));
    }

    [Fact]
    public void Trace_WhenMatrixIsNotSquare_ThrowsInvalidOperationException()
    {
        Assert.Throws<InvalidOperationException>(() => new Matrix<double>(2, 3).Trace());
    }

    [Fact]
    public void ToString_WhenMatrixIsSmall_AlignsItsColumns()
    {
        var a = Matrix<double>.From([[1, 2.5, 1.0 / 3], [100, -0.001, 4], [7, 8, 9]]);

        string[] lines =
        [
            "  1     2.5  0.333333",
            "100  -0.001         4",
            "  7       8         9"
        ];
        Assert.Equal(lines, $"{a}".Split('\n'));
    }

    [Fact]
    public void ToString_WhenMatrixIsLarge_ShowsTheCornersAndTheSize()
    {
        var a = Matrix<double>.Create(500, 11, (i, j) => 1000 * i + j);

        string[] lines =
        [
            "     0       1       2  ...       8       9      10",
            "  1000    1001    1002  ...    1008    1009    1010",
            "  2000    2001    2002  ...    2008    2009    2010",
            "   ...     ...     ...  ...     ...     ...     ...",
            "497000  497001  497002  ...  497008  497009  497010",
            "498000  498001  498002  ...  498008  498009  498010",
            "499000  499001  499002  ...  499008  499009  499010",
            "(500 by 11)"
        ];
        Assert.Equal(lines, $"{a}".Split('\n'));
    }

    [Fact]
    public void ToString_WhenOnlyTheColumnsAreMany_ShowsTheSizeToo()
    {
        Assert.EndsWith("\n(2 by 11)", $"{new Matrix<double>(2, 11)}");
    }

    [Fact]
    public void ToString_WhenThereAreNoEntries_ShowsTheSize()
    {
        Assert.Equal("(0 by 3)", $"{new Matrix<double>(0, 3)}");
    }
}
