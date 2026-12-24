using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class NormalTests
{
    private static readonly Normal Standard = Normal.FromStandardDeviation(0, 1);

    [Fact]
    public void Density_WhenGivenWorkedExamples_ReturnsExpectedValues()
    {
        // at the mean of a standard normal, the density is 1 / root(2 * pi) = 0.398942280401...
        const double Peak = 0.398942280401433;
        Assert.Equal(Peak, Standard.Density(0), precision: 14);

        // a standard deviation of 2 makes the bell twice as wide, so half as high. At z = 1 it has dropped to exp(-1/2)
        Assert.Equal(Peak / 2 * Math.Exp(-0.5), Normal.FromStandardDeviation(1, 2).Density(3), precision: 14);

        // a bell 10 times as narrow is 10 times as high, which is above 1
        Assert.Equal(Peak * 10, Normal.FromStandardDeviation(0, 0.1).Density(0), precision: 13);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(0.7)]
    [InlineData(10)]
    [InlineData(12.34)]
    public void FromStandardDeviation_WhenRead_GivesTheSameNumberBackAndIsNotAVariance(double number)
    {
        var normal = Normal.FromStandardDeviation(170, number);

        // the variance is stored, so this is the root of a rounded square, and it must still be exact
        Assert.Equal(number, normal.StandardDeviation);
        Assert.Equal(Normal.FromVariance(170, number * number), normal);

        // the same number means something else as a variance
        Assert.NotEqual(Normal.FromVariance(170, number), normal);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_DividesTheVarianceByN()
    {
        // the mean is 40 / 8 = 5, and the squared distances from it are 9 + 1 + 1 + 1 + 0 + 0 + 4 + 16 = 32
        double[] values = [2, 4, 4, 4, 5, 5, 7, 9];

        Assert.Equal(Normal.FromVariance(5, 32 / 8), Normal.Fit(values));
    }

    [Fact]
    public void CumulativeProbability_WhenAtTheMean_IsAHalf()
    {
        Assert.Equal(0.5, Normal.FromStandardDeviation(3, 2).CumulativeProbability(3));
    }

    [Theory]
    [InlineData(1, 0.682689492137086)]
    [InlineData(2, 0.954499736103642)]
    [InlineData(3, 0.997300203936740)]
    public void CumulativeProbability_WhenWithinOneTwoOrThreeDeviations_Is68Then95Then99Percent(
        int deviations, double expected)
    {
        // heights with a mean of 170 and a standard deviation of 10
        var heights = Normal.FromStandardDeviation(170, 10);

        var within = heights.CumulativeProbability(170 + 10 * deviations)
            - heights.CumulativeProbability(170 - 10 * deviations);

        // expected values are 1 - erfc(deviations / root(2)) to 40 digits, from Python's mpmath
        Assert.Equal(expected, within, precision: 14);
    }

    [Fact]
    public void LogDensity_WhenGivenWorkedExamples_ReturnsExpectedValues()
    {
        // log(1 / root(2 * pi)) = -log(2 * pi) / 2 = -0.918938533204673
        Assert.Equal(-0.918938533204673, Standard.LogDensity(0), precision: 12);

        // one standard deviation from the mean takes away 1/2, and a standard deviation of 2 takes away log(2)
        var normal = Normal.FromStandardDeviation(1, 2);
        Assert.Equal(-0.918938533204673 - 0.5 - Math.Log(2), normal.LogDensity(3), precision: 12);

        // 40 standard deviations from the mean take away 40^2 / 2 = 800, where the density itself rounds to 0
        Assert.Equal(0, Standard.Density(40));
        Assert.Equal(-800.918938533204673, Standard.LogDensity(40), precision: 12);
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenMirroredInTheMean_AreSymmetric()
    {
        var normal = Normal.FromStandardDeviation(3, 2);

        // more than a distance above the mean is as likely as more than that distance below it
        foreach (var distance in new[] { 0.25, 1, 3.75, 4, 4.25, 10 })
        {
            Assert.Equal(normal.Density(3 - distance), normal.Density(3 + distance));

            var below = normal.CumulativeProbability(3 - distance);
            Assert.Equal(1 - below, normal.CumulativeProbability(3 + distance), precision: 15);

            // no digits are lost far out, so these are the same double
            Assert.Equal(below, normal.ProbabilityAbove(3 + distance));
        }
    }

    [Theory]
    [InlineData(-0.5, 0.30853753872598689636)]
    [InlineData(-2, 0.0227501319481792072)]
    [InlineData(-3, 0.0013498980316300945267)]
    [InlineData(-4, 3.1671241833119921254e-5)]
    [InlineData(-5, 2.8665157187919391167e-7)]
    [InlineData(-10, 7.619853024160526066e-24)]
    [InlineData(-20, 2.7536241186062336951e-89)]
    [InlineData(-20.1, 3.68968086372138955e-90)]
    [InlineData(-37, 5.7255712225245768227e-300)]
    [InlineData(-37.1, 1.40471196631062213e-301)]
    public void CumulativeProbability_WhenFarBelowTheMean_KeepsItsDigits(double z, double expected)
    {
        // expected values are erfc(-z / root(2)) / 2 to 40 digits, from Python's mpmath
        // at z = -37.1, z^2 / 2 is 688.205, and doubles there are 1e-13 apart. If the rounding of z^2, or of
        // z / root(2), stayed in the answer, exp would turn it into the same relative error
        Assert.Equal(expected, Standard.CumulativeProbability(z), 5e-15 * expected);
    }

    [Theory]
    [InlineData(-5.3, 3.17134921671597816e-7)]
    [InlineData(20.1, 7.43452538968031216e-89)]
    [InlineData(-37.1, 5.21526219883198425e-300)]
    public void Density_WhenFarFromTheMean_KeepsItsDigits(double z, double expected)
    {
        // from mpmath, as above
        Assert.Equal(expected, Standard.Density(z), 1e-15 * expected);
    }

    [Fact]
    public void Quantile_WhenGivenWorkedExample_ReturnsExpectedValue()
    {
        var heights = Normal.FromStandardDeviation(170, 10);

        // 1.96 standard deviations of 10 above the mean, and as far below it
        Assert.Equal(189.6, heights.Quantile(0.975), precision: 2);
        Assert.Equal(150.4, heights.Quantile(0.025), precision: 2);
        Assert.Equal(170, heights.Quantile(0.5));
    }

    [Theory]
    [InlineData(0.49, -0.025068908258711058)]
    [InlineData(0.4, -0.253347103135799799)]
    [InlineData(0.025, -1.959963984540054236)]
    [InlineData(0.005, -2.575829303548900761)]
    [InlineData(1e-10, -6.361340902404056205)]
    [InlineData(1e-100, -21.273453560965324295)]
    [InlineData(1e-300, -37.047096299361199237)]
    public void Quantile_WhenInTheLowerTail_KeepsItsDigits(double probability, double expected)
    {
        // expected values are to 17 digits or more, from Python's decimal and mpmath
        // 0.4 is among those that need every step of Newton's method
        Assert.Equal(expected, Standard.Quantile(probability), 1e-14 * Math.Abs(expected));
    }

    [Fact]
    public void Quantile_WhenAtTheEndsOfADouble_StaysCloseToTheTrueValue()
    {
        // from Python's mpmath. The largest double below 1 leaves 1.1e-16 above it
        Assert.Equal(8.2095361516013869, Standard.Quantile(Math.BitDecrement(1.0)), 1e-14);

        // so close to 0, doubles are 5e-324 apart, so the area itself has hardly a digit
        Assert.Equal(-38.467405617144346, Standard.Quantile(double.Epsilon), 0.01);
    }

    [Fact]
    public void Quantile_WhenVarianceIsZero_ReturnsTheMean()
    {
        Assert.Equal(3, Normal.FromVariance(3, 0).Quantile(0.1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(97.5)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotInsideZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => Standard.Quantile(probability));
    }

    [Fact]
    public void CumulativeProbability_WhenXGrows_NeverFalls()
    {
        // from where the answer is 0 to where it is 1
        AssertNeverFalls(-40, 0.001, 80_000);

        // ErrorFunction changes its method at 1, which is root(2) here on each side, so look closer there
        // a step of 1e-13 raises the answer by about 1.5e-14, well above its rounding of about 3e-16
        AssertNeverFalls(-Math.Sqrt(2) - 1e-9, 1e-13, 20_000);
        AssertNeverFalls(Math.Sqrt(2) - 1e-9, 1e-13, 20_000);

        // and Normal changes its own at -2
        AssertNeverFalls(-2 - 1e-9, 1e-13, 20_000);

        void AssertNeverFalls(double start, double step, int count)
        {
            var previous = Standard.CumulativeProbability(start);
            for (var i = 1; i <= count; i++)
            {
                var next = Standard.CumulativeProbability(start + i * step);
                Assert.True(next >= previous, $"Falls from {previous:R} to {next:R} at {start + i * step:R}");
                previous = next;
            }
        }
    }

    [Fact]
    public void LogDensity_WhenVarianceIsNearTheLargestDouble_IsFinite()
    {
        // 2 * pi * 1e308 overflows, but its log is only about 711
        var expected = -0.918938533204673 - 154 * Math.Log(10);

        Assert.Equal(expected, Normal.FromVariance(0, 1e308).LogDensity(0), precision: 10);
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenGivenNaNOrInfinity_ReturnNaNOrTheLimit()
    {
        var normal = Normal.FromStandardDeviation(3, 2);

        Assert.Equal(double.NaN, normal.Density(double.NaN));
        Assert.Equal(0, normal.Density(double.NegativeInfinity));
        Assert.Equal(0, normal.Density(double.PositiveInfinity));

        Assert.Equal(double.NaN, normal.CumulativeProbability(double.NaN));
        Assert.Equal(0, normal.CumulativeProbability(double.NegativeInfinity));
        Assert.Equal(1, normal.CumulativeProbability(double.PositiveInfinity));

        Assert.Equal(double.NaN, normal.ProbabilityAbove(double.NaN));
        Assert.Equal(1, normal.ProbabilityAbove(double.NegativeInfinity));
        Assert.Equal(0, normal.ProbabilityAbove(double.PositiveInfinity));
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenVarianceIsZero_DescribeASingleValue()
    {
        var normal = Normal.FromVariance(3, 0);

        Assert.Equal(0, normal.CumulativeProbability(2.9));
        Assert.Equal(1, normal.CumulativeProbability(3));
        Assert.Equal(double.NaN, normal.CumulativeProbability(double.NaN));
        Assert.Equal(1, normal.ProbabilityAbove(2.9));
        Assert.Equal(0, normal.ProbabilityAbove(3));
        Assert.Equal(double.NaN, normal.ProbabilityAbove(double.NaN));
        Assert.Throws<CalculationException>(() => normal.Density(3));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesANormalDistribution()
    {
        const int Count = 100_000;
        var normal = Normal.FromStandardDeviation(3, 2);
        var random = new Random(1);

        var draws = normal.Sample(random, Count);
        var mean = draws.Average();
        var variance = draws.Sum(draw => (draw - mean) * (draw - mean)) / (Count - 1);

        AssertMean(3, mean, variance: 4, Count);

        // the variance is a mean of squared distances. For a normal, those have a variance of 2 * variance^2
        AssertMean(4, variance, 2 * 4 * 4, Count);

        // other shapes can match both, but a normal keeps 68.27% of its draws within one standard deviation of 2
        AssertShare(0.682689, draws.Count(draw => Math.Abs(draw - 3) < 2), Count);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesCumulativeProbability()
    {
        const int Count = 100_000;
        var normal = Normal.FromStandardDeviation(3, 2);
        var random = new Random(1);

        var draws = normal.Sample(random, Count);

        // on both sides of the mean, and in both tails
        foreach (var x in new[] { -2, 0, 2, 3, 4, 6, 8 })
        {
            AssertShare(normal.CumulativeProbability(x), draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenGivenACount_DrawsNeighboursThatAreIndependent()
    {
        // draws 0 and 1 share a random point, and so do 2 and 3
        const int Pairs = 100_000;
        var draws = Normal.FromStandardDeviation(3, 2).Sample(new Random(1), 2 * Pairs);
        var pairs = draws.Chunk(2).Select(pair => Vector<double>.From(pair)).ToArray();

        AssertMeanAndCovariance(Vector<double>.From([3, 3]), Matrix<double>.From([[4, 0], [0, 4]]), pairs);

        // a covariance of 0 does not rule out that both are far from the mean together. Then more than 0.3173^2 of the
        // pairs would have both more than a standard deviation away
        var bothFar = pairs.Count(pair => Math.Abs(pair[0] - 3) > 2 && Math.Abs(pair[1] - 3) > 2);
        AssertShare(0.317311 * 0.317311, bothFar, Pairs);
    }

    [Fact]
    public void Sample_WhenDrawnOneAtATime_GivesTheFirstOfEachPair()
    {
        // both start from the same random points, and one draw uses only half of its point
        var normal = Normal.FromStandardDeviation(3, 2);
        var random = new Random(1);

        var pairs = normal.Sample(new Random(1), 2000).Chunk(2);

        Assert.All(pairs, pair => Assert.Equal(pair[0], normal.Sample(random), 1e-13));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    public void Sample_WhenGivenACount_ReturnsThatMany(int count)
    {
        var draws = Standard.Sample(new Random(1), count);

        Assert.Equal(count, draws.Length);
        Assert.DoesNotContain(0, draws); // a place that was missed
    }

    [Fact]
    public void Sample_WhenCountIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("count", () => Standard.Sample(new Random(1), -1));
    }

    [Fact]
    public void Sample_WhenVarianceIsZero_ReturnsTheMean()
    {
        Assert.Equal(3, Normal.FromVariance(3, 0).Sample(new Random(1)));
        Assert.Equal([3, 3, 3], Normal.FromVariance(3, 0).Sample(new Random(1), 3));
    }

    [Fact]
    public void Sample_WhenRandomReturnsZero_IsFinite()
    {
        Assert.True(double.IsFinite(Standard.Sample(new FixedRandom(0))));
    }

    [Fact]
    public void LogDensity_WhenVarianceIsZero_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => Normal.FromVariance(1, 0).LogDensity(1));

        Assert.Contains("variance of 0 has no density", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void FromVariance_WhenMeanIsNotFinite_ThrowsArgumentOutOfRangeException(double mean)
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => Normal.FromVariance(mean, 1));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void FromVarianceOrStandardDeviation_WhenNegativeOrNotFinite_ThrowsArgumentOutOfRangeException(double spread)
    {
        Assert.Throws<ArgumentOutOfRangeException>("variance", () => Normal.FromVariance(0, spread));

        // the square of -1 is a good variance, so the sign has to be checked before squaring
        Assert.Throws<ArgumentOutOfRangeException>(
            "standardDeviation", () => Normal.FromStandardDeviation(0, spread));
    }
}
