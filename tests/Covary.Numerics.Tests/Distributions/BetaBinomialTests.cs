using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class BetaBinomialTests
{
    [Fact]
    public void Members_WhenThePriorIsUniform_MakeEveryCountEquallyLikely()
    {
        // Bayes' own billiard table: throw one ball, and then 4 more. The first is equally likely to be in any place
        // among the 5, so 0, 1, 2, 3 or 4 of the others lie to its left with probability 1/5 each
        var left = new BetaBinomial(4, new Beta(1, 1));

        for (var count = 0; count <= 4; count++)
        {
            Assert.Equal(0.2, left.Probability(count), 1e-15);
            Assert.Equal(0.2 * (count + 1), left.CumulativeProbability(count), 1e-15);
            Assert.Equal(0.2 * (4 - count), left.ProbabilityAbove(count), 1e-15);
        }

        // (1 + 4 + 9 + 16) / 5 - 2^2 = 2
        Assert.Equal(2, left.Mean, 1e-15);
        Assert.Equal(2, left.Variance, 1e-14);
        Assert.Equal(Math.Sqrt(2), left.StandardDeviation, 1e-14);
        Assert.Equal(1, left.Quantile(0.4));
        Assert.Equal(2, left.Quantile(0.41));
    }

    [Fact]
    public void Members_WhenThereAreAsManyTrialsAsAnIntHolds_CountEveryValue()
    {
        // with a uniform prior, the 2^31 counts from 0 to int.MaxValue are equally likely
        var share = Math.ScaleB(1, -31);
        var counts = new BetaBinomial(int.MaxValue, new Beta(1, 1));

        Assert.Equal(6 * share, counts.CumulativeProbability(5), 1e-12 * share);
        Assert.Equal(1 - 6 * share, counts.ProbabilityAbove(5), 1e-15);
        Assert.Equal(5, counts.Quantile(6 * share));
        Assert.Equal(1, counts.CumulativeProbability(int.MaxValue));
        Assert.Equal(0, counts.ProbabilityAbove(int.MaxValue));
    }

    [Fact]
    public void Quantile_WhenProbabilityIsOne_IsTheNumberOfTrials()
    {
        // so many successes are rare for a share near 1 in 100, and the total rounds to 1 before them
        var counts = new BetaBinomial(100, new Beta(10, 1000));

        Assert.Equal(100, counts.Quantile(1));
        Assert.True(counts.Quantile(Math.BitDecrement(1)) < 100);
    }

    [Fact]
    public void Probability_WhenTheNextTrialsArePredicted_IsLaplacesRuleOfSuccession()
    {
        // after 7 of 10 and a uniform prior, the next trial succeeds with probability (7 + 1) / (10 + 2)
        var next = new BetaBinomial(1, new Beta(7 + 1, 3 + 1));

        Assert.Equal(8 / 12.0, next.Probability(1), 1e-15);
        Assert.Equal(4 / 12.0, next.Probability(0), 1e-15);
    }

    [Fact]
    public void Probability_WhenComparedWithItsIntegral_AveragesTheBinomialOverTheBeta()
    {
        var share = new Beta(2.5, 4);
        var counts = new BetaBinomial(12, share);

        for (var k = 0; k <= 12; k++)
        {
            var average = Integral.Between(p => new Binomial(12, p).Probability(k) * share.Density(p), 0, 1);
            Assert.Equal(average, counts.Probability(k), 1e-9 * average);
        }
    }

    [Theory]
    [InlineData(10, 0.5, 0.5, 3, 0.065460205078125, 0.4080352783203125, 0.5919647216796875)]
    [InlineData(1000, 2, 30, 300, 0.0000101830781660090791, 0.999743806077948944, 0.000256193922051056127)]
    [InlineData(1000, 2000, 30, 850, 1.194490307466953e-47, 1.85273339269290479e-47, 1)]
    [InlineData(100, 1e-20, 3, 5, 1.80780430984274888e-21, 1, 1.52081762635637421e-20)]
    public void Members_WhenComparedWithHighPrecisionValues_Agree(
        int trials, double a, double b, int value, double probability, double below, double above)
    {
        // from Python's mpmath, with 90 digits
        var counts = new BetaBinomial(trials, new Beta(a, b));

        Assert.Equal(1, counts.Probability(value) / probability, 1e-12);
        Assert.Equal(1, counts.CumulativeProbability(value) / below, 1e-12);
        Assert.Equal(1, counts.ProbabilityAbove(value) / above, 1e-12);
    }

    [Fact]
    public void LogProbability_WhenSuccessIsNearlyCertain_StillHasAChanceOfAFailure()
    {
        // from mpmath. The probability of a success rounds to 1, and 1 less that would be 0, with a log of -infinity
        var counts = new BetaBinomial(5, new Beta(3, 1e-20));

        Assert.Equal(-1.0928571428571428e-20, counts.LogProbability(5), 1e-14);
    }

    [Theory]
    [InlineData(1_000_000, -49.375956200363941)]
    [InlineData(2_000_000_000, -79.779548047575270)]
    public void LogProbability_WhenMillionsOfTrialsAllSucceed_KeepsItsDigits(int trials, double expected)
    {
        // from mpmath. The log of a probability near 1 is multiplied by the number of trials, and so is its rounding
        var counts = new BetaBinomial(trials, new Beta(3, 4));

        Assert.Equal(expected, counts.LogProbability(trials), 1e-12);
    }

    [Fact]
    public void Members_WhenTheProbabilityIsNearlyKnown_TendToTheBinomial()
    {
        var known = new Binomial(20, 0.3);
        var nearly = new BetaBinomial(20, new Beta(3e12, 7e12));

        Assert.Equal(known.Mean, nearly.Mean, 1e-14);
        Assert.Equal(known.Variance, nearly.Variance, 1e-10);
        for (var k = 0; k <= 20; k++)
        {
            Assert.Equal(1, nearly.Probability(k) / known.Probability(k), 1e-9);
        }
    }

    [Fact]
    public void Members_WhenAValueCannotHappen_AreZeroOrOne()
    {
        var counts = new BetaBinomial(3, new Beta(2, 5));

        Assert.Equal(0, counts.Probability(-1));
        Assert.Equal(double.NegativeInfinity, counts.LogProbability(4));
        Assert.Equal(0, counts.CumulativeProbability(-1));
        Assert.Equal(1, counts.CumulativeProbability(3));
        Assert.Equal(1, counts.ProbabilityAbove(-1));
        Assert.Equal(0, counts.ProbabilityAbove(3));
        Assert.Equal(1, new BetaBinomial(0, new Beta(2, 5)).Probability(0));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbabilities()
    {
        const int Count = 100_000;
        var counts = new BetaBinomial(5, new Beta(0.5, 1.5));

        var draws = counts.Sample(new Random(1), Count);

        AssertMean(counts.Mean, draws.Average(), counts.Variance, Count);
        for (var k = 0; k <= 5; k++)
        {
            AssertShare(counts.Probability(k), draws.Count(draw => draw == k), Count);
        }
    }

    [Fact]
    public void Constructor_WhenASettingHasNoMeaning_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => new BetaBinomial(-1, new Beta(1, 1)));
        Assert.Throws<ArgumentNullException>("successProbability", () => new BetaBinomial(1, null!));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        var counts = new BetaBinomial(3, new Beta(1, 1));

        Assert.Throws<ArgumentOutOfRangeException>("probability", () => counts.Quantile(probability));
    }
}
