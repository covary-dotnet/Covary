using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>How small a singular value or a leftover variance has to be to count as 0.</summary>
public class RankLimitTests
{
    private static readonly double Epsilon = Math.Pow(2, -52);
    private static readonly double[] Units = [1.0 / (1 << 20), 1, 1 << 20];

    [Theory]
    [InlineData(2, 2)]
    [InlineData(30, 30)]
    [InlineData(200, 3)]
    [InlineData(3, 200)]
    public void Svd_WhenAValueIsNearTheLimit_ComparesItWithTheLargestEntryAndTheSize(int rows, int columns)
    {
        // 1 and v on the diagonal are the singular values. Below 10 * epsilon * root(rows * columns), v counts as 0
        var limit = 10 * Epsilon * Math.Sqrt(rows * columns);
        foreach (var unit in Units)
        {
            var kept = WithValue(1.1 * limit * unit, unit);
            var dropped = WithValue(0.9 * limit * unit, unit);

            Assert.Equal(2, Svd<double>.Factorize(kept).Rank);
            Assert.Equal(1, kept.PseudoInverse()[1, 1] * 1.1 * limit * unit, 1e-14);

            // an answer for a value of 0 has no part along it, and does not divide by it
            Assert.Equal(1, Svd<double>.Factorize(dropped).Rank);
            Assert.Equal(0, dropped.PseudoInverse()[1, 1]);
            Assert.Equal(1 / unit, dropped.PseudoInverse()[0, 0], 1e-15 / unit);
        }

        Matrix<double> WithValue(double v, double unit) =>
            Matrix<double>.Create(rows, columns, (i, j) => i != j || i > 1 ? 0 : i == 0 ? unit : v);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(30)]
    [InlineData(60)]
    public void Rank_WhenRowsAreMadeFromAThirdOfThem_IsThatThird(int n)
    {
        // whole numbers, and the same in tenths, where every entry is rounded
        var random = new Random(n);
        var rank = n / 3;
        var few = Matrix<double>.Create(rank, n, (_, _) => random.Next(-9, 10));
        var weights = Matrix<double>.Create(n, rank, (i, j) => i < rank ? (i == j ? 1 : 0) : random.Next(-2, 3));

        foreach (var unit in new[] { 1, 0.1, 1e-7, 1e5 })
        {
            var a = weights * few * unit;
            Assert.Equal(rank, Svd<double>.Factorize(a).Rank);

            // for a covariance, 1e-12 of the largest variance is what the remarks advise
            var covariance = a * a.Transpose();
            var tolerance = 1e-12 * Enumerable.Range(0, n).Max(i => covariance[i, i]);
            Assert.Equal(rank, PivotedCholesky<double>.Factorize(covariance, tolerance).Rank);
        }
    }

    [Fact]
    public void PivotedCholesky_WhenAVarianceIsNearTheTolerance_IgnoresItOnlyBelow()
    {
        // for independent variables the first leaves all of the second variance, v
        foreach (var unit in Units)
        {
            foreach (var tolerance in new[] { 1e-12, 1e-6 })
            {
                Assert.Equal(1, RankWith(0.9 * tolerance));
                Assert.Equal(2, RankWith(1.1 * tolerance));

                int RankWith(double v) => PivotedCholesky<double>.Factorize(
                    Matrix<double>.From([[unit, 0], [0, v * unit]]), tolerance * unit).Rank;
            }
        }
    }

    [Fact]
    public void PivotedCholesky_WhenAMatrixIsNearlyACovariance_AcceptsTenTimesTheTolerance()
    {
        // [1, 1 + d; 1 + d, 1] is not a covariance. The first row leaves -2d - d^2 of the second variance
        foreach (var unit in Units)
        {
            foreach (var tolerance in new[] { 1e-12, 1e-6 })
            {
                foreach (var n in new[] { 2, 30 })
                {
                    var close = PivotedCholesky<double>.Factorize(With(4.9 * tolerance), tolerance * unit);
                    Assert.Equal(n - 1, close.Rank);

                    var error = Assert.Throws<CalculationException>(
                        () => PivotedCholesky<double>.Factorize(With(5.1 * tolerance), tolerance * unit));
                    Assert.Contains("not positive semidefinite", error.Message);

                    Matrix<double> With(double d) => Matrix<double>.CreateSymmetric(
                        n, (i, j) => unit * (i == j ? 1 : i + j == 1 ? 1 + d : 0));
                }
            }
        }
    }

    [Theory]
    [InlineData(20)]
    [InlineData(100)]
    public void GeneralizedSymmetricEigen_WhenLittleIsLeftOfAVariance_RefusesWhereATenthCanBeRounding(int n)
    {
        // I, but with [1, 1; 1, 1 + d] in a corner. The first variable keeps d of its variance of 1 once the second is
        // known, and n * epsilon is a tenth of that at d = 10 * n * epsilon
        foreach (var unit in Units)
        {
            // the smallest value of the corner is d / 2, up to a share of d, so the largest of A * x = value * B * x is
            // 2 / d for A = I
            var inside = 12 * n * Epsilon;
            var values = GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(n), Corner(inside)).Values;
            Assert.Equal(1, values[0] * unit * inside / 2, 0.1);

            var error = Assert.Throws<CalculationException>(() => GeneralizedSymmetricEigen<double>.Factorize(
                Matrix<double>.Identity(n), Corner(8 * n * Epsilon)));
            Assert.Contains("b is singular to within rounding", error.Message);

            Matrix<double> Corner(double d) => Matrix<double>.CreateSymmetric(
                n, (i, j) => unit * (i == 1 && j == 1 ? 1 + d : i == j || i + j == 1 ? 1 : 0));
        }
    }

    [Fact]
    public void PrincipalComponents_WhenAColumnHardlyVaries_RefusesWhatRoundingCanLeave()
    {
        // two rows that differ by k * epsilon have a standard deviation of k * epsilon / root(2)
        // that is 9.4e-16 of the mean for k = 6, and 1.1e-15 for k = 7. The limit is 1e-15, whatever the unit
        foreach (var unit in Units)
        {
            var fit = PrincipalComponents.Fit(WithGap(7 * Epsilon), standardize: false);
            Assert.Equal(1, fit.Directions[0, 0], 1e-15);
            Assert.Equal(1, fit.ProportionOfVariance[0], 1e-15);

            var error = Assert.Throws<CalculationException>(
                () => PrincipalComponents.Fit(WithGap(6 * Epsilon), standardize: false));
            Assert.Contains("The rows are all the same", error.Message);

            Matrix<double> WithGap(double gap) => Matrix<double>.From([[unit, 3], [unit * (1 + gap), 3]]);
        }
    }

    [Fact]
    public void NonNegativeLeastSquares_WhenAnAmountIsOnlyRounding_IsExactlyZero()
    {
        // x is b here. Beside 1, less than 10 * epsilon = 2.2e-15 cannot be told from rounding
        foreach (var unit in Units)
        {
            var kept = NonNegativeLeastSquares.SolveClosest(Matrix<double>.Identity(2), [unit, 2.5e-15 * unit]);
            Assert.Equal(2.5e-15 * unit, kept[1], 1e-25 * unit);

            var dropped = NonNegativeLeastSquares.SolveClosest(Matrix<double>.Identity(2), [unit, 2.0e-15 * unit]);
            Assert.Equal(0, dropped[1]);
        }
    }
}
