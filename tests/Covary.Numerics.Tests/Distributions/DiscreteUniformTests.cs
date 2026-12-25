using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.QuantileAssertions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class DiscreteUniformTests
{
    [Fact]
    public void DiscreteUniform_WhenDieHasSixSides_MatchesWorkedExample()
    {
        var die = new DiscreteUniform(1, 6);

        Assert.Equal(1.0 / 6, die.Probability(1));
        Assert.Equal(1.0 / 6, die.Probability(6));
        Assert.Equal(0, die.Probability(0));
        Assert.Equal(0, die.Probability(7));

        Assert.Equal(-Math.Log(6), die.LogProbability(6), precision: 15);
        Assert.Equal(double.NegativeInfinity, die.LogProbability(7));

        // (1 + 2 + 3 + 4 + 5 + 6) / 6 = 21 / 6
        Assert.Equal(3.5, die.Mean);

        // the distances from 3.5 are 0.5, 1.5 and 2.5, twice each
        // 2 * (0.25 + 2.25 + 6.25) / 6 = 17.5 / 6
        Assert.Equal(17.5 / 6, die.Variance, precision: 14);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, 0)]
    [InlineData(1, 1.0 / 6)]
    [InlineData(3, 0.5)]
    [InlineData(6, 1)]
    [InlineData(7, 1)]
    public void CumulativeProbability_WhenDieHasSixSides_CountsTheFacesUpToTheValue(int value, double expected)
    {
        Assert.Equal(expected, new DiscreteUniform(1, 6).CumulativeProbability(value));
    }

    [Theory]
    [InlineData(-1, 1)]
    [InlineData(0, 1)]
    [InlineData(1, 5.0 / 6)]
    [InlineData(4, 1.0 / 3)] // 5 and 6, but not 4
    [InlineData(6, 0)]
    [InlineData(7, 0)]
    public void ProbabilityAbove_WhenDieHasSixSides_LeavesOutTheValueItself(int value, double expected)
    {
        Assert.Equal(expected, new DiscreteUniform(1, 6).ProbabilityAbove(value));
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(0.1, 1)]
    [InlineData(0.4, 3)] // 2 faces have only 2/6 = 0.33
    [InlineData(0.5, 3)] // 3 faces have exactly 0.5
    [InlineData(0.51, 4)]
    [InlineData(1, 6)]
    public void Quantile_WhenDieHasSixSides_IsTheFirstFaceWithEnough(double probability, int expected)
    {
        Assert.Equal(expected, new DiscreteUniform(1, 6).Quantile(probability));
    }

    [Theory]
    [InlineData(10, 1 - 0.7, 3)] // 0.30000000000000004, but 3 of 10 values are enough for 0.3
    [InlineData(10, 0.1 + 0.2, 3)]
    [InlineData(6, 1 - 1 / 3.0, 4)]
    [InlineData(int.MaxValue, 1 / 3.0, 715827883)] // 1/3 of them is 715827882.33
    public void Quantile_WhenAProbabilityIsRounded_DoesNotGoOneTooFar(int count, double probability, int expected)
    {
        Assert.Equal(expected, new DiscreteUniform(1, count).Quantile(probability));
    }

    [Fact]
    public void Quantile_WhenGivenEveryCumulativeProbability_IsExact()
    {
        // for some of these, value / count * count rounds to just above or just below the value
        for (var count = 1; count <= 200; count++)
        {
            var uniform = new DiscreteUniform(-3, count - 4);

            AssertExactAtEveryStep(uniform.CumulativeProbability, uniform.Quantile, uniform.Min, uniform.Max - 1);
            Assert.Equal(uniform.Max, uniform.Quantile(1));
        }
    }

    [Fact]
    public void DiscreteUniform_WhenRangeIncludesNegatives_MatchesWorkedExample()
    {
        // -2, -1, 0, 1 and 2 are five values with mean 0, and their squares average (4 + 1 + 0 + 1 + 4) / 5 = 2
        var uniform = new DiscreteUniform(-2, 2);

        Assert.Equal(0.2, uniform.Probability(-2));
        Assert.Equal(0, uniform.Mean);
        Assert.Equal(2, uniform.Variance);
        Assert.Equal(Math.Sqrt(2), uniform.StandardDeviation);
        Assert.Equal(0.4, uniform.CumulativeProbability(-1));
    }

    [Fact]
    public void DiscreteUniform_WhenRangeIsEveryInt_DoesNotOverflow()
    {
        // there are 2^32 ints, one more below 0 than above it
        var every = new DiscreteUniform(int.MinValue, int.MaxValue);

        Assert.Equal(Math.Pow(2, -32), every.Probability(0));
        Assert.Equal(-0.5, every.Mean);
        Assert.Equal(Math.Pow(2, 64) / 12, every.Variance);
        Assert.Equal(0.5, every.CumulativeProbability(-1));
        Assert.Equal(1, every.CumulativeProbability(int.MaxValue));
        Assert.Equal(0.5, every.ProbabilityAbove(-1));
        Assert.Equal(int.MinValue, every.Quantile(0));
        Assert.Equal(-1, every.Quantile(0.5));
        Assert.Equal(int.MaxValue, every.Quantile(1));

        // 100 draws that all fall on the same side of 0 would happen about once in 10^30 seeds
        var random = new Random(1);
        var draws = every.Sample(random, 100);
        Assert.Contains(draws, draw => draw < 0);
        Assert.Contains(draws, draw => draw > 0);
    }

    [Fact]
    public void Sample_WhenDieIsRolledManyTimes_LandsOnEveryFaceEqually()
    {
        const int Count = 100_000;
        var die = new DiscreteUniform(1, 6);
        var random = new Random(1);

        var rolls = die.Sample(random, Count);
        Assert.All(rolls, roll => Assert.InRange(roll, 1, 6));

        for (var face = 1; face <= 6; face++)
        {
            AssertShare(1.0 / 6, rolls.Count(roll => roll == face), Count);
        }
    }

    [Fact]
    public void Sample_WhenGivenACount_DrawsTheSameValuesAsOneAtATime()
    {
        var die = new DiscreteUniform(1, 6);
        var random = new Random(1);
        int[] oneAtATime = [die.Sample(random), die.Sample(random), die.Sample(random)];

        Assert.Equal(oneAtATime, die.Sample(new Random(1), 3));
        Assert.Empty(die.Sample(random, 0));
        Assert.Throws<ArgumentOutOfRangeException>("count", () => die.Sample(random, -1));
    }

    [Fact]
    public void Members_WhenMinEqualsMax_DescribeASingleValue()
    {
        var uniform = new DiscreteUniform(3, 3);

        Assert.Equal(1, uniform.Probability(3));
        Assert.Equal(0, uniform.LogProbability(3));
        Assert.Equal(0, uniform.Variance);
        Assert.Equal(3, uniform.Quantile(0.5));
        Assert.Equal(3, uniform.Sample(new Random(1)));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => new DiscreteUniform(1, 6).Quantile(probability));
    }

    [Fact]
    public void Constructor_WhenMaxIsBelowMin_ThrowsArgumentOutOfRangeException()
    {
        var exception = Assert.Throws<ArgumentOutOfRangeException>("max", () => new DiscreteUniform(6, 1));

        Assert.Equal(1, exception.ActualValue);
        Assert.Contains("min, which is 6", exception.Message);
    }
}
