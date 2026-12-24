using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.HardMatrices;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class PivotedCholeskyTests
{
    [Fact]
    public void Factorize_WhenGivenWorkedExample_StartsWithTheLargestVariance()
    {
        // a = [2 2; 2 4], and row 1 has the most variance, 4
        // first column:  [2, 4] / root(4) = [1, 2], which leaves row 0 with 2 - 1^2 = 1
        // second column: [1, 0] / root(1) = [1, 0], which leaves nothing
        // so R = [1 1; 2 0], still in the original row order
        var factor = PivotedCholesky<double>.Factorize(Matrix<double>.From([[2, 2], [2, 4]]), 1e-12);

        Assert.Equal(2, factor.Rank);
        Assert.Equal([1, 2], factor.Multiply(Vector<double>.From([1, 0])).AsSpan().ToArray());
        Assert.Equal([1, 0], factor.Multiply(Vector<double>.From([0, 1])).AsSpan().ToArray());
        Assert.Equal([8, 6], factor.Multiply(Vector<double>.From([3, 5])).AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenOneRowDeterminesTheOther_ReturnsRankOne()
    {
        // R = [1; 1], so both rows are the same multiple of the first z, and the second z is not used
        var factor = PivotedCholesky<double>.Factorize(Matrix<double>.From([[1, 1], [1, 1]]), 1e-12);

        Assert.Equal(1, factor.Rank);
        Assert.Equal([3, 3], factor.Multiply(Vector<double>.From([3, 99])).AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenEveryEntryIsZero_ReturnsRankZero()
    {
        var factor = PivotedCholesky<double>.Factorize(new Matrix<double>(2, 2), 0);

        Assert.Equal(0, factor.Rank);
        Assert.Equal([0, 0], factor.Multiply(new Vector<double>(0)).AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenAPointIsRepeated_RebuildsTheMatrixFromTwoColumns()
    {
        var a = RbfCovariance([1, 1, 2]);

        var factor = PivotedCholesky<double>.Factorize(a, 1e-12);

        Assert.Equal(2, factor.Rank);
        AssertRebuilds(a, factor, 1e-11);
    }

    [Fact]
    public void Factorize_WhenGridIsDense_RebuildsAMatrixThatCholeskyRefuses()
    {
        // 50 points within one length scale, so neighbouring rows are almost identical
        var a = RbfCovariance(Enumerable.Range(0, 50).Select(i => i / 49.0).ToArray());

        var factor = PivotedCholesky<double>.Factorize(a, 1e-12);

        Assert.False(Cholesky<double>.TryFactorize(a, out _));
        Assert.True(factor.Rank < 25, $"Rank was {factor.Rank}");
        AssertRebuilds(a, factor, 1e-11);
    }

    [Fact]
    public void Factorize_WhenToleranceIsZero_StillFactorizesAPositiveDefiniteMatrix()
    {
        // root(2) is rounded, so subtracting its square from 2 does not leave exactly 0
        var a = Matrix<double>.From([[2, 1], [1, 2]]);

        var factor = PivotedCholesky<double>.Factorize(a, 0);

        Assert.Equal(2, factor.Rank);
        AssertRebuilds(a, factor, 1e-15);
    }

    // variance up to the tolerance is ignored, and so is a negative one up to 10 times that
    [Theory]
    [InlineData(1e-13)]
    [InlineData(-1e-13)]
    [InlineData(-5e-12)]
    public void Factorize_WhenLastVarianceIsWithinTheTolerance_IgnoresIt(double last)
    {
        var a = Matrix<double>.From([[1, 0], [0, last]]);

        Assert.Equal(1, PivotedCholesky<double>.Factorize(a, 1e-12).Rank);
    }

    [Fact]
    public void Factorize_WhenGivenFloats_ReturnsExpectedColumns()
    {
        // the worked example at the top. Its steps give whole numbers, so a float is exact too
        var factor = PivotedCholesky<float>.Factorize(Matrix<float>.From([[2, 2], [2, 4]]), 1e-6f);

        Assert.Equal(2, factor.Rank);
        Assert.Equal([8, 6], factor.Multiply(Vector<float>.From([3, 5])).AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<double>.From([[2, 2], [2, 4]]);

        PivotedCholesky<double>.Factorize(a, 1e-12);

        AssertRows(a, [2, 2], [2, 4]);
    }

    [Theory]
    [InlineData(1, 0, -1)] // the last pivot is negative
    [InlineData(1, 0, -2e-11)] // negative by more than 10 times the tolerance
    [InlineData(0, 1, 0)] // no variance at all, but a covariance of 1
    [InlineData(1, 2, 1)] // a correlation of 2
    public void Factorize_WhenMatrixIsNotSemidefinite_ThrowsCalculationException(
        double first, double below, double last)
    {
        var a = Matrix<double>.From([[first, below], [below, last]]);

        var error = Assert.Throws<CalculationException>(() => PivotedCholesky<double>.Factorize(a, 1e-12));

        Assert.Contains("not a covariance", error.Message);
    }

    [Fact]
    public void Factorize_WhenOverflowProducesNaN_ThrowsCalculationException()
    {
        // 1e305 / root(1e-9) is above the largest double, and the infinity it gives turns into NaN
        var a = Matrix<double>.From([[1e-9, 1e305, 0], [1e305, 0, 0], [0, 0, 1e-10]]);
        var badRowFirst = Matrix<double>.From([[0, 1e305, 0], [1e305, 1e-9, 0], [0, 0, 1e-10]]);

        Assert.Throws<CalculationException>(() => PivotedCholesky<double>.Factorize(a, 1e-12));
        Assert.Throws<CalculationException>(() => PivotedCholesky<double>.Factorize(badRowFirst, 1e-12));
    }

    [Fact]
    public void Factorize_WhenTheHalvesDifferWithinTheTolerance_UsesTheLowerOne()
    {
        var factor = PivotedCholesky<double>.Factorize(Matrix<double>.From([[1, 0.501], [0.5, 1]]), 2e-3);

        AssertRebuilds(Matrix<double>.From([[1, 0.5], [0.5, 1]]), factor, 1e-15);
    }

    [Theory]
    [InlineData(1e-3, 0.9e-3, true)]
    [InlineData(1e-3, 1.1e-3, false)]
    [InlineData(1e-9, 0.9e-9, true)]
    [InlineData(1e-9, -1.1e-9, false)]
    [InlineData(1e-12, 5e-6, false)]
    [InlineData(0, 4e-16, true)] // the last digit of a product, whatever the tolerance
    [InlineData(0, 1e-14, false)]
    public void Factorize_WhenTheHalvesDiffer_LetsTheToleranceDecide(double tolerance, double difference, bool expected)
    {
        foreach (var unit in new[] { 1, 1e-100, 1e100 })
        {
            var a = Matrix<double>.From([[1, 0.5 + difference], [0.5, 1]]) * unit;

            var error = Record.Exception(() => PivotedCholesky<double>.Factorize(a, tolerance * unit));

            if (expected) Assert.Null(error);
            else Assert.Contains("(1, 0)", Assert.IsType<ArgumentException>(error).Message);
        }
    }

    [Fact]
    public void Factorize_WhenGivenFloats_LetsTheToleranceDecideToo()
    {
        var a = Matrix<float>.From([[1, 0.501f], [0.5f, 1]]);

        Assert.Equal(2, PivotedCholesky<float>.Factorize(a, 2e-3f).Rank);
        Assert.Throws<ArgumentException>("a", () => PivotedCholesky<float>.Factorize(a, 1e-6f));
    }

    [Theory]
    [InlineData(1e-12)]
    [InlineData(1e-9)]
    [InlineData(1e-6)]
    public void Factorize_WhenGivenInverses_KeepsToTheToleranceOrThrows(double tolerance)
    {
        var refused = 0;
        for (var seed = 0; seed < 100; seed++)
        {
            var random = new Random(seed);
            var a = InverseByLu(CovarianceWithCondition(Math.Pow(10, 1 + seed % 7), 2 + seed % 9, random));
            a /= a.Diagonal().ToArray().Max();
            var apart = (a - a.Transpose()).LargestMagnitude;

            if (apart > tolerance)
            {
                Assert.Throws<ArgumentException>("a", () => PivotedCholesky<double>.Factorize(a, tolerance));
                refused++;
            }
            else
            {
                // 10 below the diagonal, and one more above it
                AssertRebuilds(a, PivotedCholesky<double>.Factorize(a, tolerance), 11 * tolerance + 1e-14);
            }

            // the mean has no halves that differ, so the tolerance only has to be above the rounding of the inverse
            var mean = (a + a.Transpose()) / 2;
            AssertRebuilds(mean, PivotedCholesky<double>.Factorize(mean, tolerance), 10 * tolerance + 1e-14);
        }

        Assert.Equal(tolerance == 1e-12, refused > 0);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSymmetric_ThrowsArgumentException()
    {
        var a = Matrix<double>.From([[1, 0.5], [0, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => PivotedCholesky<double>.Factorize(a, 1e-12));

        Assert.Contains("entry (1, 0) is 0, but (0, 1) is 0.5", error.Message);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSquare_ThrowsArgumentException()
    {
        var a = new Matrix<double>(2, 3);

        Assert.Throws<ArgumentException>("a", () => PivotedCholesky<double>.Factorize(a, 1e-12));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var a = Matrix<double>.From([[1, 0], [value, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => PivotedCholesky<double>.Factorize(a, 1e-12));

        Assert.Contains("(1, 0)", error.Message);
    }

    [Theory]
    [InlineData(-1e-12)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenToleranceIsInvalid_ThrowsArgumentOutOfRangeException(double tolerance)
    {
        var a = Matrix<double>.Identity(2);

        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => PivotedCholesky<double>.Factorize(a, tolerance));
    }

    [Fact]
    public void Multiply_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        // R = [1 1; 2 0], as in the first test
        var factor = PivotedCholesky<double>.Factorize(Matrix<double>.From([[2, 2], [2, 4]]), 1e-12);
        double[] array = [3, 5];

        AssertClose([8, 6], factor.Multiply(array), 0);
        AssertClose([8, 6], factor.Multiply([3, 5]), 0);
        AssertClose([8, 6], factor.Multiply(Vector<double>.From(array)), 0);
        Assert.Equal([3, 5], array);
    }

    [Fact]
    public void Multiply_WhenGivenFewerValuesThanTheRank_ThrowsArgumentException()
    {
        var factor = PivotedCholesky<double>.Factorize(Matrix<double>.Identity(2), 1e-12);

        var error = Assert.Throws<ArgumentException>("z", () => factor.Multiply([1]));

        Assert.Contains("Expected at least 2 values, but got 1", error.Message);
    }

    private static Matrix<double> RbfCovariance(double[] x) =>
        Matrix<double>.Create(x.Length, x.Length, (i, j) => Math.Exp(-(x[i] - x[j]) * (x[i] - x[j]) / 2));

    /// <summary>Checks that R * R^T = a, where column k of R is R * e_k and e_k is column k of the identity.</summary>
    private static void AssertRebuilds(Matrix<double> a, PivotedCholesky<double> factor, double tolerance)
    {
        var rebuilt = new Matrix<double>(a.Rows, a.Columns);
        for (var k = 0; k < factor.Rank; k++)
        {
            var column = factor.Multiply(Vector<double>.Create(factor.Rank, i => i == k ? 1 : 0));
            rebuilt += column.OuterProduct(column);
        }

        AssertClose(a, rebuilt, tolerance);
    }
}
