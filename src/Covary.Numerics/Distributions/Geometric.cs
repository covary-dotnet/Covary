using Covary.Numerics.Statistics;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number $k$ of independent trials up to and including the first success, such as the rolls of a die until a 6
/// comes up: $P(k) = (1 - p)^{k-1} p$, where $p$ is the probability of success. <see cref="Exponential"/> is the same
/// wait in continuous time.
/// </summary>
/// <remarks>
/// Some books and libraries count only the failures before the success, which is 1 less. For probabilities, about 12
/// digits are right.
/// </remarks>
public sealed record Geometric
{
    // a double below 1 is at most 1 - 2^-53, so no quantile or draw is above 37 / probability, and that fits in an int
    private const double SmallestProbability = 2e-8;

    // the log of the probability of a failure
    private readonly double _logFailure;

    private Geometric(double successProbability)
    {
        CheckSuccessProbability(successProbability, nameof(successProbability));

        SuccessProbability = successProbability;
        _logFailure = LogOnePlus(-successProbability);
    }

    /// <summary>
    /// Creates it from the probability $p$ of success. It counts the success too, and not only the failures before it.
    /// </summary>
    /// <param name="successProbability">The probability of success in each trial, from $2 \times 10^{-8}$ to 1.</param>
    public static Geometric CountingTrials(double successProbability) => new(successProbability);

    /// <summary>Fits by maximum likelihood: no other probability of success makes the counts more likely.</summary>
    /// <param name="trials">
    /// Independent counts of trials up to and including the first success, so at least 1. If you have counted only the
    /// failures, add 1 to each.
    /// </param>
    /// <exception cref="CalculationException">The counts are more than 50 million on average.</exception>
    public static Geometric Fit(ReadOnlySpan<int> trials)
    {
        CheckValues(trials, nameof(trials));
        if (trials.Contains(0))
            throw new ArgumentException(
                "trials has a 0, but the first success is a trial too. If you counted failures, add 1 to each",
                nameof(trials));
        CheckPositive(trials, nameof(trials));

        // n counts have n successes, and the other trials fail, so with p = the probability of success, theirs multiply
        // to p^n * (1 - p)^failures. The log of that has the derivative n / p - failures / (1 - p)
        // that is 0 at p = n / (n + failures), the share of all trials that succeeded, or 1 / mean
        var mean = trials.Mean();
        if (mean > 1 / SmallestProbability)
            throw new CalculationException(
                $"trials are {mean} on average, but must be at most {1 / SmallestProbability}");

        return new Geometric(1 / mean);
    }

    /// <summary>The probability $p$ of success in each trial.</summary>
    public double SuccessProbability { get; }

    /// <summary>The mean, $1 / p$.</summary>
    // one trial is always needed, and after a failure the wait starts again from the beginning
    // mean = 1 + (1 - p) * mean  ->  mean = 1 / p, which is 6 rolls for a 6
    public double Mean => 1 / SuccessProbability;

    /// <summary>The variance, $(1 - p) / p^2$.</summary>
    // the same step for the average of the squares: s = average of (1 + rest)^2 = 1 + (1 - p) * (2 * mean + s)
    // which gives s = (2 - p) / p^2, and variance = s - mean^2 = (1 - p) / p^2
    public double Variance => (1 - SuccessProbability) * Mean * Mean;

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability, even where the probability rounds to 0. It is minus infinity for a value that cannot
    /// happen.
    /// </summary>
    public double LogProbability(int value)
    {
        if (value < 1) return double.NegativeInfinity;

        // probability = (1 - p)^(k - 1) * p: failures first, and then a success
        // the first trial has no failures before it, and for p = 1 the log of a failure is minus infinity
        var logFailures = value == 1 ? 0 : (value - 1) * _logFailure;

        return logFailures + Math.Log(SuccessProbability);
    }

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value) => value < 1 ? 0 : -ExpMinusOne(value * _logFailure);

    /// <summary>
    /// The probability of more than this value. The value itself does not count, so for 5 trials or more, ask for
    /// <c>ProbabilityAbove(4)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        // more than k trials means that the first k all fail, with probability (1 - p)^k
        return value < 1 ? 1 : Math.Exp(value * _logFailure);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For a 6 on a die, <c>Quantile(0.95)</c> is 17.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        return Quantiles.FindWhole(probability, smallest: 1, CumulativeProbability, ProbabilityAbove, Probability);
    }

    /// <summary>Draws one value.</summary>
    public int Sample(Random random)
    {
        // inverse transform sampling: with u uniform from 0 to 1, take the first k with (1 - p)^k < 1 - u
        // which is the first whole number above log(1 - u) / log(1 - p)
        // NextDouble can return 0 but never 1, so 1 - u is never 0
        return 1 + (int)(Math.Log(1 - random.NextDouble()) / _logFailure);
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    internal static void CheckSuccessProbability(double value, string name)
    {
        if (value is not (>= SmallestProbability and <= 1))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be from {SmallestProbability} to 1");
    }
}
