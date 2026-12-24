using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>Checks that a quantile has the right probability below it.</summary>
internal static class QuantileAssertions
{
    /// <summary>
    /// The accuracy is a share of each probability, so a small one has to keep its digits. Room is how far rounding may
    /// move the quantile, besides to the next double.
    /// </summary>
    public static void AssertUndoesBothProbabilities(
        IContinuousDistribution distribution, double probability, double accuracy, double room = 0)
    {
        // the exact answer is between the doubles on both sides of x. One below 1e-300 is given as 0
        var x = distribution.Quantile(probability);
        var before = Math.BitDecrement(x - room);
        var after = Math.Max(Math.BitIncrement(x + room), x == 0 ? 1e-300 : double.NegativeInfinity);

        Assert.InRange(
            probability,
            distribution.CumulativeProbability(before) * (1 - accuracy),
            distribution.CumulativeProbability(after) * (1 + accuracy));
        Assert.InRange(
            1 - probability,
            distribution.ProbabilityAbove(after) * (1 - accuracy),
            distribution.ProbabilityAbove(before) * (1 + accuracy));
    }

    /// <summary>
    /// For whole numbers, the quantile of exactly the cumulative probability of a value is that value, and one that is
    /// higher by more than rounding gives the next one. The cumulative probability must grow at every value from first
    /// to last, and stay below 1.
    /// </summary>
    public static void AssertExactAtEveryStep(
        Func<int, double> cumulativeProbability, Func<double, int> quantile, int first, int last)
    {
        for (var value = first; value <= last; value++)
        {
            var cumulative = cumulativeProbability(value);

            // close to 1, the next double is already much further away than that
            var higher = Math.Max(cumulative + 1e-11 * (1 - cumulative), Math.BitIncrement(cumulative));

            Assert.Equal(value, quantile(cumulative));
            Assert.Equal(value + 1, quantile(higher));
        }
    }
}
