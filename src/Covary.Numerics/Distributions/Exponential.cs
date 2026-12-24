using Covary.Numerics.Calculus;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The time $x$ until the next event, when events come at a steady rate $\lambda$ and are independent: one does not
/// affect another. Its density is $\lambda e^{-\lambda x}$, and its mean is $1 / \lambda$.
/// </summary>
public sealed record Exponential : IContinuousDistribution
{
    /// <param name="rate">The average number of events per unit of time. Must be above 0.</param>
    public Exponential(double rate)
    {
        CheckPositive(rate, nameof(rate));

        Rate = rate;
    }

    /// <summary>Fits by maximum likelihood: no other rate makes the values more likely.</summary>
    /// <param name="values">
    /// Independent times of at least 0. If you leave out waits that are not over yet, the others are too short on
    /// average.
    /// </param>
    /// <exception cref="CalculationException">The values are all 0, so no rate is large enough.</exception>
    public static Exponential Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        CheckNotNegative(values, nameof(values));

        // the densities of all n values multiply to rate^n * exp(-rate * sum_i(x_i)), so the log of the product is
        // n * log(rate) - rate * sum_i(x_i). Its derivative, n / rate - sum_i(x_i), is 0 at rate = 1 / mean
        return new Exponential(RateFor(1, values.Mean()));
    }

    /// <summary>The rate $\lambda$, the average number of events in one unit of time.</summary>
    public double Rate { get; }

    /// <summary>The mean, $1 / \lambda$.</summary>
    // 3 events an hour are 1/3 of an hour apart on average
    public double Mean => 1 / Rate;

    /// <summary>The variance, $1 / \lambda^2$.</summary>
    // variance = average of the squares - square of the average = 2 / rate^2 - (1 / rate)^2 = 1 / rate^2
    // the average of the squares is the area under x^2 * Density(x), which integrating by parts twice makes 2 / rate^2
    public double Variance => Mean * Mean;

    public double StandardDeviation => Mean;

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        if (x < 0) return 0;

        // nothing happens before x, with probability exp(-rate * x) (ProbabilityAbove shows why)
        // and then an event comes, at the given rate
        return Rate * Math.Exp(-Rate * x);
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below 0.</summary>
    public double LogDensity(double x) => x < 0 ? double.NegativeInfinity : Math.Log(Rate) - Rate * x;

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x) => WithSlope(x, LogDensity(x.Value), -Rate);

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= 0) return 0;

        // 1 - exp(-rate * x), because the wait is longer than x with probability exp(-rate * x)
        return -ExpMinusOne(-Rate * x);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= 0) return 1;

        // cut the time x into n tiny pieces, each with an event with probability about rate * x / n
        // all n are empty with probability (1 - rate * x / n)^n, which tends to exp(-rate * x) as n grows
        // 1 - CumulativeProbability(x) would lose a small answer: for exp(-40) = 4e-18 it rounds to 1 - 1 = 0
        return Math.Exp(-Rate * x);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For 2 events an
    /// hour, <c>Quantile(0.95)</c> is 1.5: 95% of the waits are shorter than an hour and a half.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        // probability = 1 - exp(-rate * x)  ->  x = -log(1 - probability) / rate
        return -LogOnePlus(-probability) / Rate;
    }

    public double Sample(Random random)
    {
        // inverse transform sampling: pick u uniformly from 0 to 1, and return the x where CumulativeProbability(x) = u
        // the draw is 5 or less when u <= CumulativeProbability(5), which happens with exactly that probability
        // u = 1 - exp(-rate * x)  ->  x = -log(1 - u) / rate
        // NextDouble gives a multiple of 2^-53 below 1, so 1 - u is exact and never 0, and the plain log loses nothing
        var u = random.NextDouble();

        return -Math.Log(1 - u) / Rate;
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The rate that gives this many events in the mean of the values that are being fitted.</summary>
    internal static double RateFor(double events, double mean)
    {
        var rate = events / mean;
        if (!double.IsFinite(rate))
            throw new CalculationException("values are all 0, or so close to it that no rate is large enough");

        return rate;
    }
}
