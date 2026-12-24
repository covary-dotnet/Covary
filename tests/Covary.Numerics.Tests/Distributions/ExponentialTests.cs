using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class ExponentialTests
{
    [Fact]
    public void Members_WhenRateIsTwo_MatchHandWorkedValues()
    {
        // two events an hour are half an hour apart on average
        var wait = new Exponential(2);

        Assert.Equal(0.5, wait.Mean);
        Assert.Equal(0.25, wait.Variance);
        Assert.Equal(0.5, wait.StandardDeviation);

        // exp(-2 * x) is a half at x = log(2) / 2, so half of the waits are over by then, and the density has halved
        var half = Math.Log(2) / 2;
        Assert.Equal(2, wait.Density(0));
        Assert.Equal(1, wait.Density(half), precision: 15);
        Assert.Equal(0.5, wait.CumulativeProbability(half), precision: 15);
        Assert.Equal(0.5, wait.ProbabilityAbove(half), precision: 15);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExamples_IsOneOverTheMean()
    {
        // the mean is 9 / 3 = 3, so events come 3 apart
        Assert.Equal(new Exponential(1 / 3.0), Exponential.Fit([1, 2, 6]));
        Assert.Equal(new Exponential(0.25), Exponential.Fit([4]));
        Assert.Equal(new Exponential(2), Exponential.Fit([0, 1]));
    }

    [Fact]
    public void Fit_WhenThereIsNoRate_SpeaksOfTheValues()
    {
        var negative = Assert.Throws<ArgumentException>("values", () => Exponential.Fit([1, -2]));
        Assert.StartsWith("values[1] is -2, but must be at least 0", negative.Message);

        foreach (var values in new double[][] { [0, 0], [1e-320] })
        {
            var tooSmall = Assert.Throws<CalculationException>(() => Exponential.Fit(values));
            Assert.StartsWith("values are all 0", tooSmall.Message);
        }
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenOutsideTheRange_StopAtTheEnds()
    {
        var wait = new Exponential(2);

        Assert.Equal(0, wait.Density(-1));
        Assert.Equal(0, wait.CumulativeProbability(-1));
        Assert.Equal(0, wait.CumulativeProbability(0));
        Assert.Equal(1, wait.CumulativeProbability(double.PositiveInfinity));
        Assert.Equal(1, wait.ProbabilityAbove(-1));
        Assert.Equal(0, wait.ProbabilityAbove(double.PositiveInfinity));
    }

    [Fact]
    public void LogDensity_WhenGivenWorkedExamples_ReturnsExpectedValues()
    {
        var wait = new Exponential(2);

        Assert.Equal(Math.Log(2), wait.LogDensity(0));
        Assert.Equal(Math.Log(wait.Density(3)), wait.LogDensity(3), precision: 14);

        // the density is 2 * exp(-2000), which rounds to 0
        Assert.Equal(0, wait.Density(1000));
        Assert.Equal(Math.Log(2) - 2000, wait.LogDensity(1000));

        Assert.Equal(double.NegativeInfinity, wait.LogDensity(-1));
        Assert.Equal(double.NegativeInfinity, wait.LogDensity(double.PositiveInfinity));
        Assert.Equal(double.NaN, wait.LogDensity(double.NaN));
    }

    [Fact]
    public void ProbabilityAbove_WhenTheWaitIsLong_KeepsItsDigits()
    {
        // exp(-40) to 40 digits, from Python's mpmath. 1 - CumulativeProbability(20) is 0
        Assert.Equal(4.24835425529158900e-18, new Exponential(2).ProbabilityAbove(20), 1e-32);
    }

    [Theory]
    [InlineData(1e-20, 1e-20)]
    [InlineData(1e-5, 9.99995000016666708e-6)]
    [InlineData(0.5, 0.393469340287366576)]
    public void CumulativeProbability_WhenTheWaitIsShort_KeepsItsDigits(double x, double expected)
    {
        // expected values are 1 - exp(-x) to 40 digits, from Python's mpmath
        // a few roundings of 1e-16 are fine, but 1 - Math.Exp(-x) would give 0 for the first
        Assert.Equal(expected, new Exponential(1).CumulativeProbability(x), 1e-15 * expected);
    }

    [Fact]
    public void Quantile_WhenRateIsTwo_MatchesHandWorkedValues()
    {
        var wait = new Exponential(2);

        // no wait is shorter than 0, and half of them are over by log(2) / 2
        Assert.Equal(0, wait.Quantile(0));
        Assert.Equal(Math.Log(2) / 2, wait.Quantile(0.5), precision: 15);

        // one wait in 20 is longer than log(20) / 2 = 1.498
        Assert.Equal(Math.Log(20) / 2, wait.Quantile(0.95), tolerance: 1e-14);
    }

    [Theory]
    [InlineData(1e-20, 1e-20)]
    [InlineData(1e-5, 1.0000050000333336e-5)]
    [InlineData(0.3, 0.35667494393873236)]
    [InlineData(0.9999999999, 23.025850847200089)]
    public void Quantile_WhenCloseToZeroOrOne_KeepsItsDigits(double probability, double expected)
    {
        // expected values are -log(1 - p) to 40 digits, from Python's mpmath. Math.Log(1 - p) gives 0 for the first
        var wait = new Exponential(1);

        Assert.Equal(expected, wait.Quantile(probability), 1e-15 * expected);
        Assert.Equal(probability, wait.CumulativeProbability(expected), 1e-15 * probability);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesAnExponentialDistribution()
    {
        const int Count = 100_000;
        var wait = new Exponential(2);
        var random = new Random(1);

        var draws = wait.Sample(random, Count);

        AssertMean(0.5, draws.Average(), variance: 0.25, Count);

        // for the shape, the share of waits longer than x should be exp(-2 * x)
        foreach (var x in new[] { 0.1, 0.5, 2 })
        {
            AssertShare(Math.Exp(-2 * x), draws.Count(draw => draw > x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomReturnsItsLargestValue_IsFinite()
    {
        // 1 - u is then 2^-53, the closest it gets to 0
        Assert.Equal(53 * Math.Log(2), new Exponential(1).Sample(new FixedRandom(FixedRandom.Largest)), precision: 12);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Exponential(2).Quantile(probability));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenRateIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double rate)
    {
        Assert.Throws<ArgumentOutOfRangeException>("rate", () => new Exponential(rate));
    }

    [Fact]
    public void Constructor_WhenRateIsAWholeNumberDivision_SaysHowToWriteIt()
    {
        var exception = Assert.Throws<ArgumentOutOfRangeException>("rate", () => new Exponential(1 / 10));

        Assert.Contains("1 / 10.0", exception.Message);
    }

    [Fact]
    public void Constructor_WhenRateIsNegative_DoesNotMentionDivision()
    {
        var exception = Assert.Throws<ArgumentOutOfRangeException>("rate", () => new Exponential(-1));

        Assert.StartsWith("rate must be finite and above 0", exception.Message);
        Assert.DoesNotContain("1 / 10", exception.Message);
    }
}
