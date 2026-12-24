using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number of failures before a given number of successes, in independent trials. It also describes counts that vary
/// more than a <see cref="Poisson"/>, where the rate of the events is not known exactly.
/// </summary>
/// <remarks>
/// Some books count all the trials, which is the number of successes more. For counts with mean m and variance v, where
/// v is above m, use the successes m^2 / (v - m) and the success probability m / v. For probabilities, about 12 digits
/// are right. For fewer than 0.1 successes, a small probability is only right to about 13 decimal places.
/// </remarks>
public sealed record NegativeBinomial
{
    // with SmallestProbability in Geometric, this keeps every quantile and draw small enough for an int
    private const double LargestMean = 1_000_000;

    private NegativeBinomial(double successes, double successProbability)
    {
        CheckPositive(successes, nameof(successes));
        Geometric.CheckSuccessProbability(successProbability, nameof(successProbability));

        Successes = successes;
        SuccessProbability = successProbability;
        if (Mean > LargestMean)
            throw new ArgumentOutOfRangeException(
                nameof(successes), successes, $"The mean must be at most {LargestMean}, but it is {Mean}");
    }

    /// <param name="successes">
    /// The number of successes to wait for. Must be above 0, and need not be whole. The mean can be at most a million.
    /// </param>
    /// <param name="successProbability">The probability of success in each trial, from 2e-8 to 1.</param>
    public static NegativeBinomial CountingFailures(double successes, double successProbability) =>
        new(successes, successProbability);

    public double Successes { get; }
    public double SuccessProbability { get; }

    // for whole successes, this adds up one Geometric wait for each success, without the success itself
    // a wait has 1 / p - 1 = (1 - p) / p failures on average, with a variance of (1 - p) / p^2
    public double Mean => Successes * (1 - SuccessProbability) / SuccessProbability;
    public double Variance => Mean / SuccessProbability;

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability, even where the probability rounds to 0. It is minus infinity for a value that cannot
    /// happen.
    /// </summary>
    public double LogProbability(int value)
    {
        if (value < 0) return double.NegativeInfinity;
        if (value == 0) return Successes * Math.Log(SuccessProbability);

        // probability = ((k + r - 1) choose k) * p^r * (1 - p)^k, for k failures and r successes: the last trial is a
        // success, and the k failures can be anywhere among the k + r - 1 before it
        // in gammas the coefficient is gamma(k + r) / (gamma(k + 1) * gamma(r)) = 1 / (k * beta(r, k))
        // which has a meaning for any r above 0, and leaves p^r * (1 - p)^k / beta(r, k) divided by k
        return BetaFunction.LogDensityTimesBothSides(Successes, value, SuccessProbability, 1 - SuccessProbability)
            - Math.Log(value);
    }

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < 0) return 0;

        // at most k failures come before success r when the first k + r trials have at least r successes
        // and that is the area below p under the density of a Beta(r, k + 1)
        return BetaFunction.Regularized(Successes, value + 1.0, SuccessProbability);
    }

    /// <summary>
    /// The probability of more than this value. The value itself does not count, so for 5 failures or more, ask for
    /// ProbabilityAbove(4).
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        if (value < 0) return 1;

        // the other side of the same area. 1 - CumulativeProbability(value) would lose a small answer
        return BetaFunction.Regularized(value + 1.0, Successes, 1 - SuccessProbability, SuccessProbability);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability, to within 1e-12 of it. Before the third 6 on a
    /// die, Quantile(0.95) is 33 other rolls.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        return Quantiles.FindWhole(probability, smallest: 0, CumulativeProbability);
    }

    /// <summary>The time it takes grows with the mean.</summary>
    public int Sample(Random random)
    {
        // a Poisson whose mean is itself drawn from a gamma, with shape r and rate p / (1 - p), is a negative binomial
        // this is why its counts vary more: once from the rate, and once more around it
        var mean = Math.Exp(Gamma.LogSample(random, Successes)) * (1 - SuccessProbability) / SuccessProbability;

        return Poisson.CountEvents(random, mean);
    }

    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
