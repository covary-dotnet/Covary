using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number of events $k$ in an interval of time, when events come at a steady rate and are independent: one does not
/// affect another. With a mean $\lambda$, $P(k) = \lambda^k e^{-\lambda} / k!$. <see cref="Exponential"/> is the wait
/// between them.
/// </summary>
/// <remarks>
/// For probabilities, about 12 digits are right. Sample counts every event, so it takes a mean up to a million.
/// </remarks>
public sealed record Poisson
{
    // the likely counts have to fit in an int, which ends at 2.1e9
    private const double LargestMean = 1e9;

    // Sample counts the events one by one, which takes about 0.04 s for this many
    private const double LargestMeanToSample = 1_000_000;

    /// <param name="mean">The average number of events in the interval, from 0 to a billion.</param>
    public Poisson(double mean)
    {
        if (mean is not (>= 0 and <= LargestMean))
            throw new ArgumentOutOfRangeException(nameof(mean), mean, $"mean must be from 0 to {LargestMean}");

        Mean = mean;
    }

    /// <summary>Fits by maximum likelihood: no other mean makes the counts more likely.</summary>
    /// <param name="counts">Independent counts of at least 0, all from intervals of the same length.</param>
    /// <exception cref="CalculationException">The counts are more than a billion on average.</exception>
    public static Poisson Fit(ReadOnlySpan<int> counts)
    {
        CheckValues(counts, nameof(counts));
        CheckNotNegative(counts, nameof(counts));

        // the probabilities of n counts multiply to mean^(sum of the counts) * exp(-n * mean), divided by factorials
        // the log of that has the derivative (sum of the counts) / mean - n, which is 0 at the average count
        var mean = counts.Mean();
        if (mean > LargestMean)
            throw new CalculationException($"counts are {mean} on average, but must be at most {LargestMean}");

        return new Poisson(mean);
    }

    /// <summary>The mean $\lambda$, the average number of events in the interval.</summary>
    public double Mean { get; }

    /// <summary>The variance, $\lambda$, which is the same as the mean.</summary>
    // cut the interval into n tiny pieces, each with an event with probability p = mean / n
    // that is a Binomial, with a variance of n * p * (1 - p) = mean * (1 - p), and p shrinks to 0 as n grows
    public double Variance => Mean;

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    // probability = exp(-mean) * mean^k / k!, with k = value. A Binomial with p = mean / n gives this as n grows:
    // its probability of no events, (1 - p)^n, tends to exp(-mean)
    // and its step from k - 1 events to k, a factor of (n - k + 1) / k * p / (1 - p), tends to mean / k
    // for a mean of 3, the probabilities are 0.0498, then 0.0498 * 3 / 1 = 0.149, then 0.149 * 3 / 2 = 0.224
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability. It still tells values apart where the probability rounds to 0, and is minus infinity
    /// for a value that cannot happen.
    /// </summary>
    public double LogProbability(int value) => value < 0 ? double.NegativeInfinity : LogProbability(value, Mean);

    /// <summary>The same, for a mean that can be above the limit.</summary>
    internal static double LogProbability(int value, double mean)
    {
        // seen as a function of the mean, exp(-mean) * mean^k / k! is the density of a Gamma with a shape of k + 1,
        // where gamma(k + 1) = k!
        return new Gamma(value + 1.0, rate: 1).LogDensity(mean);
    }

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value)
    {
        // at most k events happen if the wait for event k + 1 is longer than the interval. Measure time so that events
        // come at a rate of 1. Then the interval is mean long, and the wait is a Gamma with a shape of k + 1
        return value < 0 ? 0 : GammaFunction.RegularizedUpper(value + 1.0, Mean);
    }

    /// <summary>
    /// The probability of more than this value. The value itself does not count, so for 5 events or more, ask for
    /// <c>ProbabilityAbove(4)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        // the other side of the same area. 1 - CumulativeProbability(value) would lose a small answer
        return value < 0 ? 1 : GammaFunction.RegularizedLower(value + 1.0, Mean);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For a mean of 3, <c>Quantile(0.95)</c> is 6.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        return Quantiles.FindWhole(probability, smallest: 0, CumulativeProbability, ProbabilityAbove, Probability);
    }

    /// <summary>Draws one value.</summary>
    /// <exception cref="CalculationException">The mean is above a million, and a draw would take too long.</exception>
    public int Sample(Random random)
    {
        if (Mean > LargestMeanToSample)
            throw new CalculationException(
                $"The mean is {Mean}, but a draw counts every event, so it must be at most {LargestMeanToSample}");

        return CountEvents(random, Mean);
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>A draw for any mean, which takes a time that grows with it.</summary>
    internal static int CountEvents(Random random, double mean)
    {
        // let one event after another happen, and count those that come before the interval ends
        // measure time so that events come at a rate of 1. Then an interval with mean events on average is mean long
        var wait = new Exponential(1);

        var count = 0;
        for (var time = wait.Sample(random); time < mean; time += wait.Sample(random))
        {
            count++;
        }

        return count;
    }
}
