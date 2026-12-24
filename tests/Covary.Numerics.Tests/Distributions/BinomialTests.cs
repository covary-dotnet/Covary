using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.QuantileAssertions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class BinomialTests
{
    [Theory]
    [InlineData(-1, 0, 0)]
    [InlineData(0, 1.0 / 8, 1.0 / 8)]
    [InlineData(1, 3.0 / 8, 4.0 / 8)]
    [InlineData(2, 3.0 / 8, 7.0 / 8)]
    [InlineData(3, 1.0 / 8, 1)]
    [InlineData(4, 0, 1)]
    public void Binomial_WhenSuccessAndFailureAreEquallyLikely_MatchesWorkedExample(
        int successes, double probability, double cumulative)
    {
        // the 8 equally likely results of 3 coin flips are TTT, then HTT THT TTH, then HHT HTH THH, then HHH
        var binomial = new Binomial(3, 0.5);

        Assert.Equal(probability, binomial.Probability(successes), precision: 14);
        Assert.Equal(Math.Log(probability), binomial.LogProbability(successes), 1e-14);
        Assert.Equal(cumulative, binomial.CumulativeProbability(successes), precision: 14);
        Assert.Equal(1 - cumulative, binomial.ProbabilityAbove(successes), precision: 14);
    }

    [Fact]
    public void Binomial_WhenSuccessIsMoreLikely_MatchesWorkedExample()
    {
        // HHT, HTH and THH each have the probability 0.9 * 0.9 * 0.1 = 0.081
        var binomial = new Binomial(3, 0.9);
        Assert.Equal(0.243, binomial.Probability(2), precision: 14);
        Assert.Equal(0.9, binomial.SuccessProbability);

        // each trial adds 0.9 to the mean and 0.9 * 0.1 to the variance
        Assert.Equal(2.7, binomial.Mean, precision: 14);
        Assert.Equal(0.27, binomial.Variance, precision: 14);

        // 100 trials with p = 1/2 have a variance of 100 * 1/4 = 25
        Assert.Equal(5, new Binomial(100, 0.5).StandardDeviation);
    }

    // worked out from exact whole-number coefficients and 60 digit powers in Python with mpmath
    [Theory]
    [InlineData(10_000, 0.5, 5000, 0.0079786461393821538, 0.50398932306969108)]
    [InlineData(10_000, 0.3, 2800, 5.7225516796651495e-7, 5.9154901163202707e-6)]
    [InlineData(10_000, 0.001, 10, 0.12517263665023893, 0.58303976062925741)]
    [InlineData(5000, 0.9, 4999, 9.0630565852379262e-227, 1)]
    [InlineData(1_000_000, 0.3, 300_000, 0.000870563154636680782, 0.500493319066679266)]
    public void Binomial_WhenThereAreThousandsOfTrials_MatchesHighPrecisionValues(
        int trials, double probability, int successes, double expected, double expectedCumulative)
    {
        var binomial = new Binomial(trials, probability);

        Assert.Equal(1, binomial.Probability(successes) / expected, tolerance: 1e-12);
        Assert.Equal(1, binomial.CumulativeProbability(successes) / expectedCumulative, tolerance: 1e-12);
    }

    // the exact fraction coefficient * p^successes * (1 - p)^failures, added up to 60 digits in Python with mpmath
    [Theory]
    [InlineData(100_000, 18 / 37.0, 49_999, 6.4203250365758091e-18)] // 100,000 bets on red, and not behind
    [InlineData(5000, 0.9, 4989, 1.2706801193662808e-208)]
    [InlineData(10, 1e-20, 0, 9.9999999999999995e-20)] // 1 - p rounds to 1, which must not make this 0
    [InlineData(1_000_000, 0.3, 306_000, 2.453955276932359e-39)]
    public void ProbabilityAbove_WhenTheAnswerIsSmall_KeepsItsDigits(
        int trials, double probability, int successes, double expected)
    {
        Assert.Equal(1, new Binomial(trials, probability).ProbabilityAbove(successes) / expected, tolerance: 1e-12);
    }

    [Theory]
    [InlineData(0.5, 0, -3465.7359027997265)] // 5000 * log(0.5)
    [InlineData(0.9, 100, -10806.219696781179)]
    public void LogProbability_WhenProbabilityRoundsToZero_KeepsItsDigits(
        double probability, int successes, double expected)
    {
        // expected values are the log of the exact fraction, to 40 digits, from Python's mpmath
        var binomial = new Binomial(5000, probability);

        Assert.Equal(0, binomial.Probability(successes));
        Assert.Equal(expected, binomial.LogProbability(successes), 1e-14 * Math.Abs(expected));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0.1, 0)]
    [InlineData(0.4, 1)]
    [InlineData(0.6, 2)]
    [InlineData(0.9, 3)]
    [InlineData(1, 3)]
    public void Quantile_WhenThreeCoinsAreFlipped_MatchesWorkedExample(double probability, int expected)
    {
        // the cumulative probabilities are 1/8, 4/8, 7/8 and 1
        Assert.Equal(expected, new Binomial(3, 0.5).Quantile(probability));
    }

    [Fact]
    public void Quantile_WhenHalfOfTheProbabilityIsReachedExactly_DoesNotGoOnToTheNextValue()
    {
        // an odd number of fair coins gives fewer heads than tails with a probability of 1/2
        for (var coins = 1; coins <= 201; coins += 2)
        {
            Assert.Equal((coins - 1) / 2, new Binomial(coins, 0.5).Quantile(0.5));
        }
    }

    [Fact]
    public void Quantile_WhenGivenEveryCumulativeProbability_IsExact()
    {
        // from 10 to 60 successes the probabilities are at least 1e-10, so each one changes the total
        var binomial = new Binomial(100, 0.3);

        AssertExactAtEveryStep(binomial.CumulativeProbability, binomial.Quantile, first: 10, last: 60);
    }

    [Theory]
    [InlineData(100_000, 0.486, 0.025, 48_290)]
    [InlineData(100_000, 0.486, 0.5, 48_600)]
    [InlineData(100_000, 0.486, 0.975, 48_910)]
    [InlineData(100_000, 0.486, 1 - 1e-10, 49_606)]
    [InlineData(300_000, 0.7, 1e-10, 208_401)]
    [InlineData(300_000, 0.7, 1 - 1e-10, 211_594)]
    [InlineData(300_000, 0.7, 1 - 1e-14, 211_916)]
    public void Quantile_WhenThereAreManyTrials_MatchesHighPrecisionValues(
        int trials, double successProbability, double probability, int expected)
    {
        // expected values come from adding up the exact probabilities to 40 digits, in Python with mpmath
        Assert.Equal(expected, new Binomial(trials, successProbability).Quantile(probability));
    }

    [Fact]
    public void Quantile_WhenProbabilityIsOne_IsTheLargestValueThatCanHappen()
    {
        // 100 heads have a probability of 2^-100. It is not 0, but the total rounds to 1 long before
        var binomial = new Binomial(100, 0.5);

        Assert.Equal(100, binomial.Quantile(1));
        Assert.InRange(binomial.Quantile(Math.BitDecrement(1)), 80, 95);
        Assert.Equal(100, new Binomial(100, 1e-20).Quantile(1));
    }

    [Fact]
    public void Probability_WhenProbabilityIsZeroOrOne_IsExact()
    {
        var neverSucceeds = new Binomial(5000, 0);
        Assert.Equal(1, neverSucceeds.Probability(0));
        Assert.Equal(0, neverSucceeds.Probability(1));
        Assert.Equal(1, neverSucceeds.CumulativeProbability(0));
        Assert.Equal(0, neverSucceeds.ProbabilityAbove(0));
        Assert.Equal(0, neverSucceeds.LogProbability(0));
        Assert.Equal(double.NegativeInfinity, neverSucceeds.LogProbability(1));
        Assert.Equal(0, neverSucceeds.Quantile(1));

        var alwaysSucceeds = new Binomial(5000, 1);
        Assert.Equal(1, alwaysSucceeds.Probability(5000));
        Assert.Equal(0, alwaysSucceeds.Probability(4999));
        Assert.Equal(0, alwaysSucceeds.CumulativeProbability(4999));
        Assert.Equal(1, alwaysSucceeds.ProbabilityAbove(4999));
        Assert.Equal(1, alwaysSucceeds.CumulativeProbability(5000));
        Assert.Equal(0, alwaysSucceeds.LogProbability(5000));
        Assert.Equal(double.NegativeInfinity, alwaysSucceeds.LogProbability(4999));
        Assert.Equal(5000, alwaysSucceeds.Quantile(0.001));
    }

    [Fact]
    public void ProbabilityAbove_WhenNearlyEveryTrialSucceeds_KeepsItsDigits()
    {
        // the last value has nearly all of the probability: with q = 1 - p = 1.1e-16, (1 - q)^n is about 1 - n * q
        const double Failure = 1 - (1 - 1e-16);
        var binomial = new Binomial(113_717, 1 - Failure);

        Assert.Equal(1, binomial.ProbabilityAbove(113_715));
        Assert.Equal(1 - 113_717 * Failure, binomial.ProbabilityAbove(113_716), 1e-15);
        Assert.Equal(0, binomial.ProbabilityAbove(113_717));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbabilities()
    {
        const int Count = 100_000;
        var binomial = new Binomial(3, 0.3);
        var random = new Random(1);

        var draws = binomial.Sample(random, Count);

        // 0.7^3, 3 * 0.3 * 0.7^2, 3 * 0.3^2 * 0.7 and 0.3^3. They add up to 1, which leaves nothing for any other value
        double[] expected = [0.343, 0.441, 0.189, 0.027];
        for (var successes = 0; successes <= 3; successes++)
        {
            AssertShare(expected[successes], draws.Count(draw => draw == successes), Count);
        }
    }

    [Fact]
    public void Members_WhenThereAreNoTrials_AlwaysCountZero()
    {
        var binomial = new Binomial(0, 0.5);

        Assert.Equal(1, binomial.Probability(0));
        Assert.Equal(1, binomial.CumulativeProbability(0));
        Assert.Equal(0, binomial.Quantile(1));
        Assert.Equal(0, binomial.Sample(new Random(1)));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Binomial(3, 0.5).Quantile(probability));
    }

    [Fact]
    public void Constructor_WhenTrialsIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => new Binomial(-1, 0.5));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Constructor_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("successProbability", () => new Binomial(3, probability));
    }
}
