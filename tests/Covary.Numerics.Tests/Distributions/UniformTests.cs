using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class UniformTests
{
    [Fact]
    public void Density_WhenRangeIsNarrowerThanOne_IsAboveOneWithATotalOfOne()
    {
        var uniform = new Uniform(0, 0.5);

        // a density of 2 is fine, because the area under it is height * width = 2 * 0.5 = 1
        Assert.Equal(2, uniform.Density(0.1));
        Assert.Equal(1, uniform.Density(0.1) * 0.5);

        // the probability of landing between 0.1 and 0.2 is an area too: 2 * 0.1 = 0.2
        Assert.Equal(0.2, uniform.CumulativeProbability(0.2) - uniform.CumulativeProbability(0.1), precision: 15);
    }

    [Fact]
    public void Members_WhenRangeIsTwoToSix_MatchHandWorkedValues()
    {
        var uniform = new Uniform(2, 6);

        // the range is 4 wide, so the density is 1/4 and the variance is 4^2 / 12 = 4/3
        Assert.Equal(4, uniform.Mean);
        Assert.Equal(4.0 / 3, uniform.Variance, precision: 15);
        Assert.Equal(2 / Math.Sqrt(3), uniform.StandardDeviation, tolerance: 1e-15);
        Assert.Equal(0.25, uniform.Density(2));
        Assert.Equal(0.25, uniform.Density(6));

        // 3 is a quarter of the way from 2 to 6
        Assert.Equal(0.25, uniform.CumulativeProbability(3));
        Assert.Equal(0.75, uniform.ProbabilityAbove(3));
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenOutsideTheRange_StopAtTheEnds()
    {
        var uniform = new Uniform(2, 6);

        Assert.Equal(0, uniform.Density(1.9));
        Assert.Equal(0, uniform.Density(6.1));
        Assert.Equal(0, uniform.CumulativeProbability(1.9));
        Assert.Equal(1, uniform.CumulativeProbability(6.1));
        Assert.Equal(1, uniform.ProbabilityAbove(1.9));
        Assert.Equal(0, uniform.ProbabilityAbove(6.1));
    }

    [Fact]
    public void LogDensity_WhenGivenWorkedExamples_ReturnsExpectedValues()
    {
        // a range of 0.5 has a density of 2 inside it, and 0 outside it
        var uniform = new Uniform(0, 0.5);

        Assert.Equal(Math.Log(2), uniform.LogDensity(0.1));
        Assert.Equal(double.NegativeInfinity, uniform.LogDensity(-0.1));
        Assert.Equal(double.NegativeInfinity, uniform.LogDensity(0.6));
        Assert.Equal(double.NaN, uniform.LogDensity(double.NaN));
    }

    [Theory]
    [InlineData(0, 2)]
    [InlineData(0.25, 3)]
    [InlineData(0.5, 4)]
    [InlineData(0.75, 5)]
    [InlineData(1, 6)]
    public void Quantile_WhenRangeIsTwoToSix_IsThatShareOfTheWay(double probability, double expected)
    {
        var uniform = new Uniform(2, 6);

        Assert.Equal(expected, uniform.Quantile(probability));
        Assert.Equal(probability, uniform.CumulativeProbability(expected));
    }

    [Fact]
    public void Quantile_WhenTheWidthIsRounded_StillEndsAtMax()
    {
        // in doubles, 0.3 + (0.9 - 0.3) is 0.9000000000000001
        Assert.Equal(0.9, new Uniform(0.3, 0.9).Quantile(1));
    }

    [Fact]
    public void ProbabilityAbove_WhenXIsJustBelowMax_KeepsItsDigits()
    {
        // 2^-60 of the range from -1 to 0 is left. CumulativeProbability rounds to 1 there
        var left = Math.Pow(2, -60);

        Assert.Equal(left, new Uniform(-1, 0).ProbabilityAbove(-left));
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenGivenNaN_ReturnNaN()
    {
        Assert.Equal(double.NaN, new Uniform(2, 6).Density(double.NaN));
        Assert.Equal(double.NaN, new Uniform(2, 6).CumulativeProbability(double.NaN));
        Assert.Equal(double.NaN, new Uniform(2, 6).ProbabilityAbove(double.NaN));
    }

    [Fact]
    public void Members_WhenMinEqualsMax_DescribeASingleValue()
    {
        var uniform = new Uniform(3, 3);

        Assert.Equal(3, uniform.Mean);
        Assert.Equal(0, uniform.Variance);
        Assert.Equal(0, uniform.CumulativeProbability(2.9));
        Assert.Equal(1, uniform.CumulativeProbability(3));
        Assert.Equal(1, uniform.ProbabilityAbove(2.9));
        Assert.Equal(0, uniform.ProbabilityAbove(3));
        Assert.Equal(3, uniform.Sample(new Random(1)));
        Assert.Equal(3, uniform.Quantile(0.1));

        Assert.Contains("has no density", Assert.Throws<CalculationException>(() => uniform.Density(3)).Message);
        Assert.Throws<CalculationException>(() => uniform.LogDensity(3));
    }

    [Fact]
    public void Mean_WhenMinPlusMaxWouldOverflow_IsFinite()
    {
        Assert.Equal(1.25e308, new Uniform(1e308, 1.5e308).Mean, 1e294);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_SpreadsEvenlyOverTheRange()
    {
        const int Count = 100_000;
        var uniform = new Uniform(2, 6);
        var random = new Random(1);

        var draws = uniform.Sample(random, Count);

        Assert.All(draws, draw => Assert.InRange(draw, 2, 6));

        AssertMean(4, draws.Average(), variance: 4.0 / 3, Count);

        // each quarter of the range is 1 wide and should get a quarter of the draws
        for (var start = 2; start < 6; start++)
        {
            AssertShare(0.25, draws.Count(draw => draw >= start && draw < start + 1), Count);
        }
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Uniform(2, 6).Quantile(probability));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Constructor_WhenMinIsNotFinite_ThrowsArgumentOutOfRangeException(double min)
    {
        Assert.Throws<ArgumentOutOfRangeException>("min", () => new Uniform(min, 1));
    }

    [Theory]
    [InlineData(0, -1)]
    [InlineData(0, double.NaN)]
    [InlineData(0, double.PositiveInfinity)]
    [InlineData(-1e308, 1e308)] // the width, 2e308, is past the largest double
    public void Constructor_WhenMaxIsBelowMinOrTooFarAway_ThrowsArgumentOutOfRangeException(double min, double max)
    {
        Assert.Throws<ArgumentOutOfRangeException>("max", () => new Uniform(min, max));
    }
}
