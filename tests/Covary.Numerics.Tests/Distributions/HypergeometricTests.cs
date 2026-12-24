using Covary.Numerics.Arithmetic;
using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.QuantileAssertions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class HypergeometricTests
{
    [Fact]
    public void Members_WhenDrawingTwoOfFiveBalls_MatchHandWorkedValues()
    {
        // 3 of the 5 balls are red, and there are (5 choose 2) = 10 pairs
        // 3 pairs are both red, 3 * 2 = 6 have one red ball, and 1 has none
        var red = new Hypergeometric(population: 5, successes: 3, sampleSize: 2);

        Assert.Equal(0.1, red.Probability(0), 1e-14);
        Assert.Equal(0.6, red.Probability(1), 1e-14);
        Assert.Equal(0.3, red.Probability(2), 1e-14);
        Assert.Equal(Math.Log(0.6), red.LogProbability(1), 1e-14);
        Assert.Equal(0.7, red.CumulativeProbability(1), 1e-14);
        Assert.Equal(0.3, red.ProbabilityAbove(1), 1e-14);
        Assert.Equal(1, red.Quantile(0.5));

        // 0.6 + 2 * 0.3 = 1.2, and 0.6 + 4 * 0.3 - 1.2^2 = 0.36
        Assert.Equal(1.2, red.Mean, 1e-15);
        Assert.Equal(0.36, red.Variance, 1e-15);
        Assert.Equal(0.6, red.StandardDeviation, 1e-15);
    }

    [Fact]
    public void Probability_WhenSettingsAreRandom_MatchesCountingTheSamples()
    {
        var random = new Random(1);
        for (var i = 0; i < 200; i++)
        {
            var population = random.Next(1, 30);
            var successes = random.Next(population + 1);
            var sampleSize = random.Next(population + 1);
            var items = new Hypergeometric(population, successes, sampleSize);

            // swapping the marked items with the drawn ones counts the same overlap
            var swapped = new Hypergeometric(population, sampleSize, successes);
            for (var k = 0; k <= Math.Min(successes, sampleSize); k++)
            {
                var others = sampleSize - k;
                var ways = others > population - successes
                    ? 0
                    : (double)WholeNumbers.Combinations(successes, k)
                        * (double)WholeNumbers.Combinations(population - successes, others);
                var expected = ways / (double)WholeNumbers.Combinations(population, sampleSize);

                Assert.Equal(expected, items.Probability(k), 1e-13 * expected);
                Assert.Equal(expected, swapped.Probability(k), 1e-13 * expected);
            }
        }
    }

    [Fact]
    public void Members_WhenPopulationIsLarge_MatchHighPrecisionValues()
    {
        // from exact fractions in Python. The distribution is the same on both sides of 2500
        var defects = new Hypergeometric(population: 10_000, successes: 5000, sampleSize: 5000);

        const double Middle = 0.0159564944341059602;
        const double Tail = 7.07310045881053191e-16;
        Assert.Equal(Middle, defects.Probability(2500), 1e-10 * Middle);
        Assert.Equal(Tail, defects.CumulativeProbability(2300), 1e-10 * Tail);
        Assert.Equal(Tail, defects.ProbabilityAbove(2699), 1e-10 * Tail);
    }

    [Fact]
    public void Members_WhenEverythingIsDrawn_AreCertain()
    {
        var all = new Hypergeometric(population: 5, successes: 3, sampleSize: 5);

        Assert.Equal(1, all.Probability(3));
        Assert.Equal(0, all.Probability(2));
        Assert.Equal(0, all.CumulativeProbability(2));
        Assert.Equal(1, all.CumulativeProbability(3));
        Assert.Equal(1, all.ProbabilityAbove(2));
        Assert.Equal(3, all.Mean);
        Assert.Equal(0, all.Variance);
        Assert.Equal(3, all.Quantile(0.5));
        Assert.Equal(3, all.Sample(new Random(1)));
    }

    [Fact]
    public void Quantile_WhenGivenEveryCumulativeProbability_IsExact()
    {
        // at least 2 of the 7 drawn must be successes, because there are only 5 failures
        var items = new Hypergeometric(population: 15, successes: 10, sampleSize: 7);

        AssertExactAtEveryStep(items.CumulativeProbability, items.Quantile, first: 2, last: 6);
    }

    [Fact]
    public void Quantile_WhenProbabilityIsOne_IsTheLargestValueThatCanHappen()
    {
        // all 50 successes can be among the 100 drawn, but the total rounds to 1 before that
        var items = new Hypergeometric(population: 1000, successes: 50, sampleSize: 100);

        Assert.Equal(50, items.Quantile(1));
        Assert.True(items.Quantile(Math.BitDecrement(1)) < 50);

        // a hand of 5 cards has at most 5 of the 13 hearts
        Assert.Equal(5, new Hypergeometric(population: 52, successes: 13, sampleSize: 5).Quantile(1));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbabilities()
    {
        const int Count = 100_000;
        var items = new Hypergeometric(population: 15, successes: 10, sampleSize: 7);

        var draws = items.Sample(new Random(1), Count);

        AssertMean(items.Mean, draws.Average(), items.Variance, Count);
        for (var k = 1; k <= 7; k++)
        {
            AssertShare(items.Probability(k), draws.Count(draw => draw == k), Count);
        }
    }

    [Fact]
    public void Sample_WhenThereAreNoSuccesses_NeverDrawsOne()
    {
        Assert.Equal(0, new Hypergeometric(population: 5, successes: 0, sampleSize: 3).Sample(new FixedRandom(0)));
    }

    [Theory]
    [InlineData(0, 0, 0, "population")]
    [InlineData(5, 6, 1, "successes")]
    [InlineData(5, -1, 1, "successes")]
    [InlineData(5, 1, 6, "sampleSize")]
    [InlineData(5, 1, -1, "sampleSize")]
    public void Constructor_WhenASettingIsOutOfRange_ThrowsArgumentOutOfRangeException(
        int population, int successes, int sampleSize, string name)
    {
        Assert.Throws<ArgumentOutOfRangeException>(name, () => new Hypergeometric(population, successes, sampleSize));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => new Hypergeometric(5, 3, 2).Quantile(probability));
    }
}
