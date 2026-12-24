using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class FisherFTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1e-9)]
    [InlineData(0.5)]
    [InlineData(1)]
    [InlineData(1e9)]
    public void Members_WhenBothHaveTwoDegreesOfFreedom_MatchTheFormulas(double x)
    {
        // each sum of squares is an Exponential with the same rate, and the share of one in both is uniform
        // the ratio is above x when the share is above x / (1 + x), so with probability 1 / (1 + x)
        var f = new FisherF(2, 2);

        Assert.Equal(1 / ((1 + x) * (1 + x)), f.Density(x), 1e-14 / ((1 + x) * (1 + x)));
        Assert.Equal(1 / (1 + x), f.ProbabilityAbove(x), 1e-14 / (1 + x));
        Assert.Equal(x / (1 + x), f.CumulativeProbability(x), 1e-14 * x / (1 + x));
    }

    [Theory]
    [InlineData(1, 0.7)]
    [InlineData(4, 2.776)]
    [InlineData(30, 10)]
    public void Members_WhenOneDegreeOfFreedomOnTop_MatchTheSquareOfT(double degrees, double t)
    {
        // t is a standard normal divided by an estimated deviation, so t^2 is one square over an estimated variance
        // t^2 is above x when t is above root(x) or below -root(x)
        var f = new FisherF(1, degrees);
        var student = new StudentT(degrees);
        var bothTails = 2 * student.ProbabilityAbove(t);

        Assert.Equal(bothTails, f.ProbabilityAbove(t * t), 1e-13 * bothTails);
        Assert.Equal(student.Density(t) / t, f.Density(t * t), 1e-13 * student.Density(t));
        Assert.Equal(Math.Pow(student.Quantile(0.975), 2), f.Quantile(0.95), 1e-11);
    }

    [Theory]
    [InlineData(3, 16, 3.24, 0.0499515039680596233)]
    [InlineData(10, 1000, 10, 3.96065609687232903e-16)]
    [InlineData(5, 2, 1e6, 9.9999930000042e-7)]
    [InlineData(1_000_000, 1_000_000, 1.004, 0.0229664458386156714)]
    public void ProbabilityAbove_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double numeratorDegrees, double denominatorDegrees, double x, double expected)
    {
        // expected values are a series for the area of the beta distribution, taken to 38 digits in Python's mpmath
        // at a million degrees, one last digit of x moves the answer by about 1e-12 of it
        var f = new FisherF(numeratorDegrees, denominatorDegrees);

        Assert.Equal(expected, f.ProbabilityAbove(x), 1e-12 * expected);
        Assert.Equal(1 - expected, f.CumulativeProbability(x), 1e-12);
    }

    [Theory]
    [InlineData(1e-307, 0.0284629031366054564, 698.036152498712009)]
    [InlineData(3, 0.980917528412099707, -6.43110724949118191)]
    public void Members_WhenThereIsLittleOfADegreeOnTop_KeepTheirDigitsNearZeroToo(
        double x, double cumulative, double logDensity)
    {
        // from mpmath. By hand, the first is close to s^0.005 = 0.0283, for a share s = 1e-307 * 0.01 / 5
        var f = new FisherF(0.01, 5);

        Assert.Equal(cumulative, f.CumulativeProbability(x), 1e-12 * cumulative);
        Assert.Equal(1 - cumulative, f.ProbabilityAbove(x), 1e-13);
        Assert.Equal(logDensity, f.LogDensity(x), 1e-12 * Math.Abs(logDensity));
    }

    [Theory]
    [InlineData(0.01)]
    [InlineData(0.5)]
    [InlineData(3)]
    [InlineData(40)]
    public void Members_WhenTwoDegreesBelow_ArePowersOfTheShare(double degrees)
    {
        // the density of a Beta(a, 1) is a * s^(a - 1), so s^a of it lies below a share s, here with a = degrees / 2
        // turned upside down, the ratio has the degrees swapped
        var (f, inverse) = (new FisherF(degrees, 2), new FisherF(2, degrees));
        var a = degrees / 2;

        foreach (var x in new[] { 1e-307, 1e-300, 1e-9, 0.3, 2 / degrees, 7, 1e9 })
        {
            var logShare = Math.Log(x) + Math.Log(a) - Math.Log(1 + x * a);
            var below = Math.Exp(a * logShare);
            var logDensity = Math.Log(a) + a * logShare - Math.Log(1 + x * a) - Math.Log(x);

            Assert.Equal(below, f.CumulativeProbability(x), 1e-12 * below);
            Assert.Equal(below, inverse.ProbabilityAbove(1 / x), 1e-12 * below);
            Assert.Equal(logDensity, f.LogDensity(x), 1e-12 * Math.Max(1, Math.Abs(logDensity)));
        }
    }

    [Theory]
    [InlineData(3, 16, 0.95, 3.23887151745358566)]
    [InlineData(1, 10, 0.95, 4.96460274373071437)]
    [InlineData(5, 2, 0.99, 99.2992964778641243)]
    [InlineData(10, 20, 0.025, 0.292522237983959153)]
    [InlineData(120, 60, 0.95, 1.46726651633646515)]
    public void Quantile_WhenComparedWithATable_Agrees(
        double numeratorDegrees, double denominatorDegrees, double probability, double expected)
    {
        // the numbers in the table at the back of a statistics book, with more digits, from mpmath
        var f = new FisherF(numeratorDegrees, denominatorDegrees);

        Assert.Equal(expected, f.Quantile(probability), 1e-12 * expected);
    }

    [Theory]
    [InlineData(1e17)]
    [InlineData(1e100)]
    public void ProbabilityAbove_WhenTheVarianceBelowIsKnown_IsThatOfAGamma(double denominatorDegrees)
    {
        // the ratio is then a chi-squared with 10 degrees of freedom divided by 10, which is a Gamma(5, 5)
        // at 1.2 the fraction in BetaFunction started at 0, which gave NaN
        var f = new FisherF(10, denominatorDegrees);

        foreach (var x in new[] { 0.5, 1.2, 3 })
        {
            Assert.Equal(new Gamma(5, 5).ProbabilityAbove(x), f.ProbabilityAbove(x), 1e-14);
        }
    }

    [Fact]
    public void Quantile_WhenTheAnswerIsVeryLarge_KeepsItsDigits()
    {
        // for F(2, 2), solve 1 / (1 + x) = 1 - p. With 1 - p = 2^-50, 1 minus the share is 1e-15
        var small = Math.Pow(2, -50);

        Assert.Equal(1 / small - 1, new FisherF(2, 2).Quantile(1 - small), 1e-13 / small);
    }

    [Theory]
    [InlineData(1, double.PositiveInfinity)]
    [InlineData(2, 1)]
    [InlineData(3, 0)]
    public void Density_WhenXIsZero_DependsOnTheDegreesOnTop(double numeratorDegrees, double expected)
    {
        Assert.Equal(expected, new FisherF(numeratorDegrees, 5).Density(0));
    }

    [Fact]
    public void LogDensity_WhenTheDensityRoundsToZero_KeepsItsDigits()
    {
        // for 2 degrees of freedom on top and m below, the density is (1 + 2x / m)^(-m / 2 - 1)
        var f = new FisherF(2, 1000);

        Assert.Equal(0, f.Density(5000));
        Assert.Equal(-501 * Math.Log(11), f.LogDensity(5000), 1e-11);
    }

    [Theory]
    [InlineData(2, double.PositiveInfinity, double.NaN)]
    [InlineData(3, 3, double.PositiveInfinity)] // 3 / (3 - 2)
    [InlineData(4, 2, double.PositiveInfinity)] // 4 / (4 - 2)
    [InlineData(6, 1.5, 6.75)] // 6 / (6 - 2), and 2 * 1.5^2 * (2 + 6 - 2) / (2 * (6 - 4))
    public void MeanAndVariance_WhenThereAreFewDegreesBelow_SayWhatDoesNotExist(
        double denominatorDegrees, double mean, double variance)
    {
        var f = new FisherF(2, denominatorDegrees);

        Assert.Equal(mean, f.Mean);
        Assert.Equal(variance, f.Variance);
        Assert.Equal(Math.Sqrt(variance), f.StandardDeviation);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var f = new FisherF(3, 5);

        Assert.Equal(0, f.Density(-1));
        Assert.Equal(double.NegativeInfinity, f.LogDensity(-1));
        Assert.Equal(0, f.CumulativeProbability(-1));
        Assert.Equal(1, f.ProbabilityAbove(-1));
        Assert.Equal(0, f.Density(double.PositiveInfinity));
        Assert.Equal(0, f.Quantile(0));
        Assert.Equal(1, f.CumulativeProbability(double.PositiveInfinity));
        Assert.Equal(0, f.ProbabilityAbove(double.PositiveInfinity));
        Assert.Equal(double.NaN, f.Density(double.NaN));
        Assert.Equal(double.NaN, f.LogDensity(double.NaN));
        Assert.Equal(double.NaN, f.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(3, 16)]
    [InlineData(200, 300)]
    public void Sample_WhenDrawnManyTimes_MatchesCumulativeProbability(
        double numeratorDegrees, double denominatorDegrees)
    {
        const int Count = 100_000;
        var f = new FisherF(numeratorDegrees, denominatorDegrees);

        var draws = f.Sample(new Random(1), Count);

        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = f.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenDegreesAreNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double degrees)
    {
        Assert.Throws<ArgumentOutOfRangeException>("numeratorDegrees", () => new FisherF(degrees, 1));
        Assert.Throws<ArgumentOutOfRangeException>("denominatorDegrees", () => new FisherF(1, degrees));
    }

    [Fact]
    public async Task Quantile_WhenTheDegreesAreTooFarApart_ThrowsAndDoesNotHang()
    {
        // the ratio of the degrees, where the search starts, rounds to 0, and from there it would never end
        var search = Task.Run(() => new FisherF(1e-250, 5e307).Quantile(0.3));

        await Assert.ThrowsAsync<CalculationException>(
            () => search.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new FisherF(3, 5).Quantile(probability));
    }
}
