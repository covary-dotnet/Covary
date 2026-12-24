using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class GammaTests
{
    [Fact]
    public void Members_WhenShapeIsThree_MatchHandWorkedValues()
    {
        // the wait for the third event, at 2 events an hour. Each of the three waits has a mean of 1/2 and a
        // variance of 1/4
        var wait = new Gamma(shape: 3, rate: 2);

        Assert.Equal(1.5, wait.Mean);
        Assert.Equal(0.75, wait.Variance);
        Assert.Equal(Math.Sqrt(0.75), wait.StandardDeviation);

        // density = 2 * (2x)^2 * exp(-2x) / 2!, and gamma(3) = 2!
        // the third event comes after 1 hour if that hour has 0, 1 or 2 events, with a mean of 2
        Assert.Equal(4 * Math.Exp(-2), wait.Density(1), 1e-14);
        Assert.Equal((1 + 2 + 2) * Math.Exp(-2), wait.ProbabilityAbove(1), 1e-14);
        Assert.Equal(1 - 5 * Math.Exp(-2), wait.CumulativeProbability(1), 1e-14);

        // 3.1478968... has 95% below it, from mpmath to 40 digits
        Assert.Equal(3.14789681093599487, wait.Quantile(0.95), 1e-13);
    }

    [Theory]
    [InlineData(new[] { 1.0, 2, 3, 4, 5 }, 3.7016438100088167, 1.2338812700029389, 1e-13)]
    [InlineData(new[] { 1e100, 2e100, 3e100 }, 5.3752094836907580, 2.6876047418453790e-100, 1e-12)]
    [InlineData(new[] { 1e-300, 1 }, 0.0028573063986484957, 0.0057146127972969914, 1e-13)]
    [InlineData(new[] { 999.0, 1000, 1001, 1003 }, 458024.22175340282, 457.68096103262835, 1e-8)]
    [InlineData(new[] { 0.99985, 1, 1.00015 }, 66666666.0832987, 66666666.0832987, 1e-6)]
    public void Fit_WhenGivenAFewValues_SolvesTheEquationForTheShape(
        double[] values, double shape, double rate, double accuracy)
    {
        // expected values are from solving the equation to 50 digits in Python's mpmath
        // the less the values vary, the more digits cancel in the logs
        var fitted = Gamma.Fit(values);

        Assert.Equal(shape, fitted.Shape, accuracy * shape);
        Assert.Equal(rate, fitted.Rate, accuracy * rate);
    }

    [Fact]
    public void Members_WhenTheyDescribeAPrecision_GiveTheInverseGammaOfAVariance()
    {
        // from mpmath, and SciPy's invgamma(3, scale=2) agrees
        const double Variance = 4;
        var precision = new Gamma(shape: 3, rate: 2);
        Assert.Equal(0.985612322033029, precision.ProbabilityAbove(1 / Variance), 1e-14);
        Assert.Equal(0.276828576124464172, 1 / precision.Quantile(1 - 0.025), 1e-13);
        Assert.Equal(3.23273011015803094, 1 / precision.Quantile(1 - 0.975), 1e-12);

        // a shape above 2 has a variance too, so the average of the draws settles
        var draws = precision.Sample(new Random(1), 100_000).Select(draw => 1 / draw).ToArray();
        AssertMean(2 / (3 - 1.0), draws.Average(), variance: 1, draws.Length);

        // with one row, an inverse Wishart is an inverse gamma with half its degrees and half its scale
        // a variance v moves by v^2 times as much as 1 / v, so its density is that much smaller
        var wishart = new InverseWishart(6, Matrix<double>.From([[4]]));
        Assert.Equal(
            wishart.LogDensity(Matrix<double>.From([[Variance]])),
            precision.LogDensity(1 / Variance) - 2 * Math.Log(Variance), 1e-13);
    }

    [Fact]
    public void Fit_WhenThereIsNoGamma_SpeaksOfTheValues()
    {
        var zero = Assert.Throws<ArgumentException>("values", () => Gamma.Fit([1, 0]));
        Assert.StartsWith("values[1] is 0, but must be above 0", zero.Message);

        // these vary by 1 in 100,000
        var steady = Assert.Throws<CalculationException>(() => Gamma.Fit([99_999, 100_000, 100_001]));
        Assert.StartsWith("values do not vary enough", steady.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-12)]
    [InlineData(0.4)]
    [InlineData(20)]
    public void Members_WhenShapeIsOne_MatchTheExponential(double x)
    {
        var gamma = new Gamma(shape: 1, rate: 2);
        var exponential = new Exponential(2);
        var above = exponential.ProbabilityAbove(x);

        Assert.Equal(exponential.Density(x), gamma.Density(x), 1e-13 * exponential.Density(x));
        Assert.Equal(exponential.CumulativeProbability(x), gamma.CumulativeProbability(x), 1e-14 * x);
        Assert.Equal(above, gamma.ProbabilityAbove(x), 1e-13 * above);
    }

    [Theory]
    [InlineData(0.5, double.PositiveInfinity)]
    [InlineData(1, 2)] // the rate
    [InlineData(1.5, 0)]
    public void Density_WhenXIsZero_DependsOnTheShape(double shape, double expected)
    {
        Assert.Equal(expected, new Gamma(shape, rate: 2).Density(0), 1e-15);
    }

    [Theory]
    [InlineData(0.001, 1e-312, 710.780963579745791)] // shape / x is too large for a double
    [InlineData(10, 5e-324, -6712.76247477251283)]
    [InlineData(1e-10, 1e300, -1e300)] // and here it is too small
    public void LogDensity_WhenXIsFarFromTheShape_KeepsItsDigits(double shape, double x, double expected)
    {
        // from mpmath
        Assert.Equal(1, new Gamma(shape, 1).LogDensity(x) / expected, 1e-13);
    }

    [Fact]
    public void LogDensity_WhenTheDensityRoundsToZero_KeepsItsDigits()
    {
        // the density of the wait for the third event is 4 * x^2 * exp(-2x)
        var wait = new Gamma(shape: 3, rate: 2);

        Assert.Equal(0, wait.Density(1000));
        Assert.Equal(Math.Log(4) + 2 * Math.Log(1000) - 2000, wait.LogDensity(1000), 1e-11);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(0.01)]
    [InlineData(0.5)]
    [InlineData(3)]
    [InlineData(200)]
    [InlineData(1e6)]
    public void Quantile_WhenProbabilityIsNearAnEnd_UndoesTheProbabilities(double shape)
    {
        var gamma = new Gamma(shape, rate: 0.1);

        foreach (var probability in new[] { 1e-200, 1e-9, 0.3, 0.5, 0.9 })
        {
            // near 0 the probability goes as x^shape. A shape of 1e-6 or 0.01 can need an x of 1e-20000
            var x = gamma.Quantile(probability);
            if (x > 0) Assert.Equal(probability, gamma.CumulativeProbability(x), 1e-11 * probability);
            else Assert.True(gamma.CumulativeProbability(1e-298) >= probability);
        }

        Assert.Equal(0, gamma.Quantile(0));
    }

    [Fact]
    public void ProbabilityAboveAndQuantile_WhenShapeIsTiny_KeepTheirDigits()
    {
        // from mpmath. Nearly every value is close to 0, and shape * E1(x) is what is left above x
        const double Above = 2.19383934417967786e-11;
        Assert.Equal(Above, new Gamma(1e-10, rate: 2).ProbabilityAbove(0.5), 1e-14 * Above);
        Assert.Equal(Above, new ChiSquared(2e-10).ProbabilityAbove(2), 1e-14 * Above);

        // E1(0.923...) = 1/4, and 1 - 2^-42 is exact
        var shape = Math.Pow(2, -40);
        Assert.Equal(0.923095170412886697, new Gamma(shape, rate: 1).Quantile(1 - shape / 4), 1e-11);
    }

    [Theory]
    [InlineData(1e12, 0.975, 1_000_001_959_964.9317)]
    [InlineData(1e18, 0.3, 999_999_999_475_599_487)]
    [InlineData(1e18, 0.975, 1_000_000_001_959_963_986)]
    public void Quantile_WhenShapeIsLarge_IsWithinRounding(double shape, double probability, double expected)
    {
        // expected values solve the integral of the density for x, in 45 digits in Python's mpmath
        // at 1e18 the standard deviation is 1e9, so a relative error of 1e-9 in x would be all of it
        Assert.Equal(expected, new Gamma(shape, rate: 1).Quantile(probability), 1e-15 * expected);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var gamma = new Gamma(shape: 2.5, rate: 2);

        Assert.Equal(0, gamma.Density(-1));
        Assert.Equal(double.NegativeInfinity, gamma.LogDensity(-1));
        Assert.Equal(0, gamma.CumulativeProbability(-1));
        Assert.Equal(1, gamma.ProbabilityAbove(-1));
        Assert.Equal(0, gamma.Density(double.PositiveInfinity));
        Assert.Equal(1, gamma.CumulativeProbability(double.PositiveInfinity));
        Assert.Equal(0, gamma.ProbabilityAbove(double.PositiveInfinity));
        Assert.Equal(double.NaN, gamma.Density(double.NaN));
        Assert.Equal(double.NaN, gamma.LogDensity(double.NaN));
        Assert.Equal(double.NaN, gamma.CumulativeProbability(double.NaN));
        Assert.Equal(double.NaN, gamma.ProbabilityAbove(double.NaN));
    }

    [Theory]
    [InlineData(0.05)]
    [InlineData(0.5)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(1000)]
    public void Sample_WhenDrawnManyTimes_MatchesCumulativeProbability(double shape)
    {
        const int Count = 100_000;
        var gamma = new Gamma(shape, rate: 2);

        var draws = gamma.Sample(new Random(1), Count);

        AssertMean(shape / 2, draws.Average(), variance: shape / 4, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = gamma.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomReturnsZero_IsFinite()
    {
        Assert.True(double.IsFinite(new Gamma(shape: 0.5, rate: 1).Sample(new FixedRandom(0))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => new Gamma(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("rate", () => new Gamma(1, setting));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Gamma(1, 1).Quantile(probability));
    }
}
