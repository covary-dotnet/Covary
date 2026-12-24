using System.Globalization;
using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>Quantiles of whole numbers for a probability close to 1, where few digits are left in it.</summary>
public class FarQuantileTests
{
    // from adding up the probabilities in whole numbers of 1200 bits, or for a geometric from mpmath with 60 digits.
    // Each is the smallest k with P(X > k) <= 1 - p, for the double p as it is
    private static readonly (Func<double, int> Quantile, double Probability, int Expected)[] Exact =
    [
        (Geometric.CountingTrials(0.01).Quantile, 1 - 1e-13, 2979),
        (Geometric.CountingTrials(0.01).Quantile, 1 - 1e-15, 3437),
        (Geometric.CountingTrials(2e-8).Quantile, 1 - 1e-9, 1036163283),
        (NegativeBinomial.CountingFailures(2.5, 1e-3).Quantile, 1 - 1e-14, 37406),
        (new Poisson(3).Quantile, 1 - 3e-16, 26),
        (new Poisson(1000).Quantile, 0.9999999999999996, 1265),
        (new Poisson(1e7).Quantile, 1 - 1e-13, 10023248),
        (new Binomial(1000, 0.7).Quantile, 0.9999999999999996, 812),
        (new Binomial(100_000_000, 0.5).Quantile, 1 - 1e-13, 50036744),
        (new BetaBinomial(1000, new Beta(1, 50)).Quantile, 0.9999999999999989, 510),
        (new Hypergeometric(population: 3000, successes: 1500, sampleSize: 1500).Quantile, 0.9999999999999967, 857)
    ];

    [Fact]
    public void Quantile_WhenProbabilityIsCloseToOne_MatchesExactArithmetic() =>
        Assert.All(Exact, row => Assert.Equal(row.Expected, row.Quantile(row.Probability)));

    [Fact]
    public void Quantile_WhenEveryStepIsAPowerOfTwo_IsExactUpToTheLastDouble()
    {
        // more than k flips until the first head means k tails, with probability 2^-k, and 1 - 2^-53 is the last double
        // below 1. The weights 1/2, 1/4, 1/8 ... give the same with one less, as they start at 0
        var flips = Geometric.CountingTrials(0.5);
        var weights = new Categorical([.. Enumerable.Range(1, 60).Select(k => Math.ScaleB(1, -k))]);

        for (var k = 1; k <= 53; k++)
        {
            var probability = 1 - Math.ScaleB(1, -k);

            Assert.Equal(k, flips.Quantile(probability));
            Assert.Equal(k - 1, weights.Quantile(probability));
        }
    }

    [Fact]
    public void Quantile_WhenWeightsAreSmallerThanRounding_StillCountsThem()
    {
        // 1 - p is 2^-53, or 1.1e-16. Each of the last 50 options has 5e-17, so 2 of them can stay above, and not 3
        var choice = new Categorical([1, 1, .. Enumerable.Repeat(1e-16, 50)]);

        Assert.Equal(49, choice.Quantile(Math.BitDecrement(1)));
    }

    [Fact]
    public void Quantile_WhenADecimalStepIsRoundedUp_DoesNotGoOnToTheNextValue()
    {
        // with a success in 9 of 10 trials, k trials are enough with probability 0.9, 0.99, 0.999 and so on. As a
        // double, 0.9999999 is 5e-17 more than that, but 7 is still the answer
        var trials = Geometric.CountingTrials(0.9);

        for (var k = 1; k <= 12; k++)
        {
            Assert.Equal(k, trials.Quantile(double.Parse("0." + new string('9', k), CultureInfo.InvariantCulture)));
        }

        Assert.Equal(0, new Binomial(1, 1e-7).Quantile(0.9999999));
        Assert.Equal(0, new Categorical([0.9999999, 1e-7]).Quantile(0.9999999));
        Assert.Equal(8, trials.Quantile(0.9999999 + 1e-15));

        // 2.6e-16 stays above 0, which is more than 1 - p = 2.2e-16, although 1 - 2.6e-16 rounds to p
        Assert.Equal(1, new Poisson(2.6e-16).Quantile(1 - Math.ScaleB(1, -52)));
    }
}
