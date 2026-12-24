using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class BernoulliTests
{
    [Fact]
    public void Bernoulli_WhenSuccessAndFailureAreEquallyLikely_MatchesWorkedExample()
    {
        var trial = new Bernoulli(0.5);

        Assert.Equal(0.5, trial.Probability(0));
        Assert.Equal(0.5, trial.Probability(1));

        // the mean is halfway between 0 and 1, and both are 1/2 away from it, so the variance is (1/2)^2
        Assert.Equal(0.5, trial.Mean);
        Assert.Equal(0.25, trial.Variance);
        Assert.Equal(0.5, trial.StandardDeviation);
    }

    [Fact]
    public void Bernoulli_WhenSuccessIsMoreLikely_MatchesWorkedExample()
    {
        // three trials in four give 1, so 1 * 3/4 + 0 * 1/4 = 3/4
        var trial = new Bernoulli(0.75);
        Assert.Equal(0.75, trial.SuccessProbability);
        Assert.Equal(0.25, trial.Probability(0));
        Assert.Equal(0.75, trial.Probability(1));
        Assert.Equal(0.75, trial.Mean);

        // (1/4)^2 * 3/4 + (3/4)^2 * 1/4 = 3/64 + 9/64 = 3/16
        Assert.Equal(0.1875, trial.Variance);
    }

    [Theory]
    [InlineData(-1, 0, 0)]
    [InlineData(0, 0.25, 0.25)]
    [InlineData(1, 0.75, 1)]
    [InlineData(2, 0, 1)]
    public void Probability_WhenAddedUpToAValue_GivesTheCumulativeProbability(
        int value, double probability, double cumulative)
    {
        var trial = new Bernoulli(0.75);

        Assert.Equal(probability, trial.Probability(value));
        Assert.Equal(Math.Log(probability), trial.LogProbability(value));
        Assert.Equal(cumulative, trial.CumulativeProbability(value));
        Assert.Equal(1 - cumulative, trial.ProbabilityAbove(value));
    }

    [Fact]
    public void LogProbability_WhenSuccessIsRare_KeepsItsDigits()
    {
        // log(1 - p) = -p - p^2 / 2 - ..., but 1 - 1e-20 rounds to 1
        Assert.Equal(-1e-20, new Bernoulli(1e-20).LogProbability(0), 1e-35);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0.25, 0)] // exactly the probability of a 0, so 0 is enough
    [InlineData(0.26, 1)]
    [InlineData(1, 1)]
    public void Quantile_WhenSuccessHasThreeChancesInFour_IsZeroUpToAQuarter(double probability, int expected)
    {
        Assert.Equal(expected, new Bernoulli(0.75).Quantile(probability));
    }

    [Fact]
    public void Quantile_WhenProbabilityIsZeroOrOne_IsTheOnlyValue()
    {
        Assert.Equal(0, new Bernoulli(0).Quantile(1));
        Assert.Equal(1, new Bernoulli(1).Quantile(0.001));

        // a probability of 0 is already reached at 0, even though a 0 cannot happen
        Assert.Equal(0, new Bernoulli(1).Quantile(0));
    }

    [Fact]
    public void Quantile_WhenSuccessIsAlmostImpossible_IsOneForAProbabilityOfOne()
    {
        // 1 - 1e-20 rounds to 1, so 0 seems to be enough
        var trial = new Bernoulli(1e-20);

        Assert.Equal(1, trial.CumulativeProbability(0));
        Assert.Equal(1, trial.Quantile(1));
        Assert.Equal(0, trial.Quantile(Math.BitDecrement(1)));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbability()
    {
        const int Count = 100_000;
        var trial = new Bernoulli(0.3);
        var random = new Random(1);

        var draws = trial.Sample(random, Count);
        Assert.All(draws, draw => Assert.InRange(draw, 0, 1));

        AssertShare(0.3, draws.Sum(), Count);
    }

    [Fact]
    public void Sample_WhenProbabilityIsZeroOrOne_IsAlwaysTheSame()
    {
        // 0 is the lowest number NextDouble can give and the easiest to get wrong, as 0 <= 0 would count as a success
        Assert.Equal(0, new Bernoulli(0).Sample(new FixedRandom(0)));
        Assert.Equal(1, new Bernoulli(1).Sample(new FixedRandom(FixedRandom.Largest)));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Bernoulli(0.5).Quantile(probability));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Constructor_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        var exception = Assert.Throws<ArgumentOutOfRangeException>(
            "successProbability", () => new Bernoulli(probability));

        Assert.Equal(probability, exception.ActualValue);
        Assert.Contains("from 0 to 1", exception.Message);
    }
}
