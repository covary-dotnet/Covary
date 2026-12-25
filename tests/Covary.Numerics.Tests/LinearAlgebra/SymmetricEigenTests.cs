using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class SymmetricEigenTests
{
    // [1, 1] and [1, -1] have length root(2), so dividing by it gives entries of this size
    private static readonly double Half = Math.Sqrt(0.5);

    [Fact]
    public void Factorize_WhenGivenWorkedExample_ReturnsValuesAndVectors()
    {
        // [2 1; 1 2] * [1, 1] = [3, 3] = 3 * [1, 1], and [2 1; 1 2] * [1, -1] = [1, -1] = 1 * [1, -1]
        var eigen = SymmetricEigen<double>.Factorize(Matrix<double>.From([[2, 1], [1, 2]]));

        AssertClose([3, 1], eigen.Values, 1e-15);
        AssertClose([Half, Half], eigen.Vectors.Column(0), 1e-15);
        AssertClose([Half, -Half], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenEntriesOfAVectorDiffer_MakesTheLargestPositive()
    {
        // [4 2; 2 1] * [2, 1] = [10, 5] = 5 * [2, 1], and [4 2; 2 1] * [-1, 2] = [0, 0]
        // both have length root(5). Mixing up rows and columns would give [2, -1] and [1, 2]
        var eigen = SymmetricEigen<double>.Factorize(Matrix<double>.From([[4, 2], [2, 1]]));

        var length = Math.Sqrt(5);
        AssertClose([5, 0], eigen.Values, 1e-15);
        AssertClose([2 / length, 1 / length], eigen.Vectors.Column(0), 1e-15);
        AssertClose([-1 / length, 2 / length], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenGivenFourRows_AgreesWithHighPrecisionValues()
    {
        // the expected values were worked out separately with 40 digits, using mpmath
        var a = Matrix<double>.From([[4, 1, -2, 2], [1, 2, 0, 1], [-2, 0, 3, -2], [2, 1, -2, -1]]);

        var eigen = SymmetricEigen<double>.Factorize(a);

        AssertClose(
            [6.8446211072349658, 2.2685314064312420, 1.0843644637732170, -2.1975169774394248], eigen.Values, 1e-14);
        AssertClose(
            [0.71804595945067963, 0.22115298815518065, -0.55735137713750958, 0.35335647489399291],
            eigen.Vectors.Column(0), 1e-14);
        AssertClose(
            [-0.17670517062447647, -0.17810046990630068, 0.28766803431970097, 0.92428491674611292],
            eigen.Vectors.Column(3), 1e-14);
    }

    [Fact]
    public void Factorize_WhenGivenManyRows_RebuildsTheMatrix()
    {
        var a = Matrix<double>.Create(30, 30, (i, j) => Math.Sin(i * j) + Math.Cos(i + j));

        var eigen = SymmetricEigen<double>.Factorize(a);

        var d = Matrix<double>.Create(30, 30, (i, j) => i == j ? eigen.Values[i] : 0);
        AssertClose(a, eigen.Vectors * d * eigen.Vectors.Transpose(), 1e-13);
        AssertClose(Matrix<double>.Identity(30), eigen.Vectors.Transpose() * eigen.Vectors, 1e-13);
        Assert.Equal(a.Trace(), eigen.Values.AsSpan().ToArray().Sum(), 1e-13);
        Assert.Equal(eigen.Values.AsSpan().ToArray().OrderDescending(), eigen.Values.AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenGivenACovariance_FindsThePrincipalComponents()
    {
        // the means are 3 and 4, so the distances from them are x: 2, -2, 1, -1 and y: 1, -1, 2, -2
        // both variances are (4 + 4 + 1 + 1) / 3 = 10 / 3, and the covariance is (2 + 2 + 2 + 2) / 3 = 8 / 3
        // [10 8; 8 10] / 3 has the eigenvectors [1, 1], with 18 / 3 = 6, and [1, -1], with 2 / 3
        double[] x = [5, 1, 4, 2];
        double[] y = [5, 3, 6, 2];
        double[][] columns = [x, y];
        var covariance = Matrix<double>.Create(2, 2, (i, j) => columns[i].SampleCovariance(columns[j]));

        var eigen = SymmetricEigen<double>.Factorize(covariance);

        // the points spread out most along [1, 1], which has 6 / (6 + 2 / 3) = 90% of the variance
        AssertClose([6, 2.0 / 3], eigen.Values, 1e-14);
        AssertClose([Half, Half], eigen.Vectors.Column(0), 1e-14);

        // data * V says how far each point is along each direction. For the first, that is (x + y) / root(2)
        // which is 10, 4, 10 and 4 over root(2), with a variance of 4 * 3^2 / 2 / 3 = 6, the first eigenvalue
        var data = Matrix<double>.Create(4, 2, (i, j) => columns[j][i]);
        var along = (data * eigen.Vectors).Column(0);
        AssertClose([10 * Half, 4 * Half, 10 * Half, 4 * Half], along, 1e-13);
        Assert.Equal(6, along.AsSpan().SampleVariance(), 1e-13);
    }

    [Fact]
    public void Factorize_WhenACovarianceHasARepeatedColumn_ReturnsAZeroValue()
    {
        // column 2 is column 0 again, so x_0 - x_2 never varies: [1, 0, -1] has the eigenvalue 0
        // the rest of the variance is in y and [1, 0, 1], with the eigenvalues (15 +- root(153)) / 3
        var a = Matrix<double>.From([[10, 8, 10], [8, 10, 8], [10, 8, 10]]) / 3;

        var eigen = SymmetricEigen<double>.Factorize(a);

        AssertClose([5 + Math.Sqrt(153) / 3, 5 - Math.Sqrt(153) / 3, 0], eigen.Values, 1e-14);
        AssertClose([Half, 0, -Half], eigen.Vectors.Column(2), 1e-14);
    }

    [Fact]
    public void Factorize_WhenValuesAreEqual_StillReturnsOrthogonalVectors()
    {
        // [1, 1, 1] has the eigenvalue 4. Any vector whose entries add up to 0 has the eigenvalue 1, such as [1, -1, 0]
        var a = Matrix<double>.From([[2, 1, 1], [1, 2, 1], [1, 1, 2]]);

        var eigen = SymmetricEigen<double>.Factorize(a);

        AssertClose([4, 1, 1], eigen.Values, 1e-14);
        var d = Matrix<double>.From([[4, 0, 0], [0, 1, 0], [0, 0, 1]]);
        AssertClose(eigen.Vectors * d, a * eigen.Vectors, 1e-14);
        AssertClose(Matrix<double>.Identity(3), eigen.Vectors.Transpose() * eigen.Vectors, 1e-14);
    }

    [Fact]
    public void Factorize_WhenMatrixIsDiagonal_SortsItWithoutRounding()
    {
        var a = Matrix<double>.From([[-3, 0, 0], [0, 0, 0], [0, 0, 49]]);

        var eigen = SymmetricEigen<double>.Factorize(a);

        AssertClose([49, 0, -3], eigen.Values, 0);
        AssertClose([0, 0, 1], eigen.Vectors.Column(0), 0);
        AssertClose([0, 1, 0], eigen.Vectors.Column(1), 0);
        AssertClose([1, 0, 0], eigen.Vectors.Column(2), 0);
    }

    [Fact]
    public void Factorize_WhenEveryEntryIsZero_ReturnsZerosAndTheAxes()
    {
        var a = new Matrix<double>(2, 2);

        var eigen = SymmetricEigen<double>.Factorize(a);

        AssertClose([0, 0], eigen.Values, 0);
        AssertClose(Matrix<double>.Identity(2), eigen.Vectors, 0);
    }

    [Fact]
    public void Factorize_WhenThereIsOneRow_ReturnsItsEntry()
    {
        var eigen = SymmetricEigen<double>.Factorize(Matrix<double>.From([[-7]]));

        AssertClose([-7], eigen.Values, 0);
        AssertClose([1], eigen.Vectors.Column(0), 0);
    }

    [Fact]
    public void Factorize_WhenThereAreNoRows_ReturnsNothing()
    {
        var eigen = SymmetricEigen<double>.Factorize(new Matrix<double>(0, 0));

        Assert.Equal(0, eigen.Values.Length);
        Assert.Equal(0, eigen.Vectors.Rows);
    }

    [Theory]
    [InlineData(1e-20)]
    [InlineData(1e20)]
    public void Factorize_WhenUnitsChange_ChangesOnlyTheValues(double unit)
    {
        // [0 1; 1 0] swaps the two entries of a vector, so it keeps [1, 1] and turns [1, -1] around
        var eigen = SymmetricEigen<double>.Factorize(Matrix<double>.From([[0, unit], [unit, 0]]));

        Assert.Equal(1, eigen.Values[0] / unit, 1e-15);
        Assert.Equal(-1, eigen.Values[1] / unit, 1e-15);
        AssertClose([Half, Half], eigen.Vectors.Column(0), 1e-15);
        AssertClose([Half, -Half], eigen.Vectors.Column(1), 1e-15);
    }

    [Theory]
    [InlineData(-1e-14)]
    [InlineData(0)]
    [InlineData(1e-14)]
    public void Factorize_WhenRoundingMovesTheLargestEntry_KeepsTheSign(double rounding)
    {
        // the first vector is close to [1, -1], and the rounding decides which entry is slightly larger
        var eigen = SymmetricEigen<double>.Factorize(Matrix<double>.From([[2, -1], [-1, 2 + rounding]]));

        AssertClose([Half, -Half], eigen.Vectors.Column(0), 1e-13);
    }

    [Fact]
    public void Factorize_WhenGivenFloats_AllowsForTheirRounding()
    {
        // [1, 1, 1] has the eigenvalue 2.1 + 1.1 + 1.1 = 4.3, and [1, -1, 0] has 2.1 - 1.1 = 1
        // a float only holds about 7 digits, so 1.1 and the next float are the same number apart from rounding
        var a = Matrix<float>.Create(3, 3, (i, j) => i == j ? 2.1f : 1.1f);
        a[0, 1] = float.BitIncrement(1.1f);

        var values = SymmetricEigen<float>.Factorize(a).Values;

        Assert.Equal(4.3f, values[0], 1e-6f);
        Assert.Equal(1f, values[1], 1e-6f);
        Assert.Equal(1f, values[2], 1e-6f);
    }

    [Fact]
    public void Factorize_WhenOnlyRoundingBreaksTheSymmetry_UsesTheLowerHalf()
    {
        // 1e-7 is large next to 1, but only 1e-13 of the largest entry, which is not in the last row
        // the lower half gives 1e6 + 1 and 1e6 - 1. Using both halves would move these by about 5e-8
        var a = Matrix<double>.From([[1e6, 1 + 1e-7, 0], [1, 1e6, 0], [0, 0, 1]]);

        AssertClose([1e6 + 1, 1e6 - 1, 1], SymmetricEigen<double>.Factorize(a).Values, 1e-8);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<double>.From([[2, 1], [1, 2]]);

        SymmetricEigen<double>.Factorize(a);

        AssertRows(a, [2, 1], [1, 2]);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSymmetric_NamesTheEntries()
    {
        var a = Matrix<double>.From([[1, 0.5 + 1e-4], [0.5, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => SymmetricEigen<double>.Factorize(a));

        Assert.Contains("(1, 0) is 0.5,", error.Message);
        Assert.Contains("(0, 1) is 0.5001", error.Message);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSquare_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("a", () => SymmetricEigen<double>.Factorize(new Matrix<double>(2, 3)));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var a = Matrix<double>.From([[1, 0], [value, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => SymmetricEigen<double>.Factorize(a));

        Assert.Contains("(1, 0)", error.Message);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-8)]
    [InlineData(1e-12)]
    [InlineData(1e-17)]
    [InlineData(1e8)]
    public void Factorize_WhenUnitsDiffer_StillFindsTheVectorsOfTheSmallValues(double unit)
    {
        // [2 1; 1 2] has the values 3 and 1, with the vectors [1, 1] and [1, -1]. The first variable is on its own
        var small = unit * unit;
        var a = Matrix<double>.From([[1, 0, 0], [0, 2 * small, small], [0, small, 2 * small]]);

        var eigen = SymmetricEigen<double>.Factorize(a);

        var first = unit < 1 ? 1 : 0; // where the pair starts, from the largest value to the smallest
        Assert.Equal(3, eigen.Values[first] / small, 1e-14);
        Assert.Equal(1, eigen.Values[first + 1] / small, 1e-14);
        AssertClose([0, Half, Half], eigen.Vectors.Column(first), 1e-15);
        AssertClose([0, Half, -Half], eigen.Vectors.Column(first + 1), 1e-15);
    }
}
