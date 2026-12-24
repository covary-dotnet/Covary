using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number of successes $k$ in $n$ independent trials, such as the number of heads in 10 flips of a coin:
/// $P(k) = \binom{n}{k} p^k (1 - p)^{n-k}$, where $p$ is the probability of success in each trial.
/// </summary>
/// <remarks>
/// For probabilities, about 12 digits are right, and 10 far out in the tails of a billion trials.
/// </remarks>
public sealed record Binomial
{
    private readonly Bernoulli _trial;

    /// <param name="trials">The number of trials $n$.</param>
    /// <param name="successProbability">The probability $p$ of success in each trial, from 0 to 1.</param>
    public Binomial(int trials, double successProbability)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(trials);

        Trials = trials;
        _trial = new Bernoulli(successProbability);
    }

    /// <summary>The number of trials $n$.</summary>
    public int Trials { get; }

    /// <summary>The probability $p$ of success in each trial.</summary>
    public double SuccessProbability => _trial.SuccessProbability;

    /// <summary>The mean, $np$.</summary>
    // each trial gives 1 or 0, and their sum is the number of successes. The mean of a sum is the sum of the means
    public double Mean => Trials * _trial.Mean;

    /// <summary>The variance, $np(1 - p)$.</summary>
    // variances add up too, but only because the trials are independent
    public double Variance => Trials * _trial.Variance;

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this many successes.</summary>
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability. It still tells values apart where the probability rounds to 0, and is minus infinity
    /// for a value that cannot happen.
    /// </summary>
    public double LogProbability(int value) =>
        value < 0 || value > Trials
            ? double.NegativeInfinity
            : LogProbability(value, Trials - value, SuccessProbability, 1 - SuccessProbability);

    /// <summary>The same, for a caller whose 1 - p is above 0 even where p itself rounds to 1.</summary>
    internal static double LogProbability(int successes, int failures, double p, double oneMinusP)
    {
        // probability = (n choose k) * p^k * (1 - p)^(n - k), with k successes in n trials
        // the powers are the probability of one sequence, in any order: HHT and THH both have p * p * (1 - p)
        // with no successes, or no failures, there is only one sequence
        if (successes == 0 && failures == 0) return 0; // where 0 * log(0) would give NaN
        if (successes == 0) return failures * (p < 0.5 ? LogOnePlus(-p) : Math.Log(oneMinusP));
        if (failures == 0) return successes * (oneMinusP < 0.5 ? LogOnePlus(-oneMinusP) : Math.Log(p));

        // n choose k counts the sequences. 2 heads in 3 flips are HHT, HTH or THH, and only one of them can happen at a
        // time, so their probabilities add: 3 * 0.6^2 * 0.4 = 0.432 for p = 0.6
        // for 10,000 trials the count reaches 10^3008, too large for a double. But n choose k = n! / (k! * (n - k)!) is
        // n / (k * (n - k) * beta(k, n - k)), because beta(a, b) = (a - 1)! * (b - 1)! / (a + b - 1)!
        // and the powers divided by beta(k, n - k) never get that large
        return BetaFunction.LogDensityTimesBothSides(successes, failures, p, oneMinusP)
            + Math.Log(((double)successes + failures) / ((double)successes * failures));
    }

    /// <summary>The cumulative distribution function: the probability of this many successes or fewer.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < 0) return 0;

        // the probabilities of 0 to Trials successes add up to exactly 1
        if (value >= Trials) return 1;

        // this is Probability(0) + ... + Probability(value), but that sum can have millions of terms
        // so let every trial draw a number from 0 to 1, and succeed if it is below p. At most k trials succeed when
        // number k + 1, from the smallest up, is above p. Its distance from 1 has a Beta(n - k, k + 1), so the answer
        // is the area below 1 - p under that. For 1 trial and k = 0 that is Beta(1, 1), which is flat, so it is 1 - p
        return BetaFunction.Regularized(Trials - value, value + 1.0, 1 - SuccessProbability, SuccessProbability);
    }

    /// <summary>
    /// The probability of more than this many successes. The value itself does not count, so for 5 successes or more,
    /// ask for <c>ProbabilityAbove(4)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        if (value < 0) return 1;
        if (value >= Trials) return 0;

        // the other side of the same area. 1 - CumulativeProbability(value) would lose a small answer
        return BetaFunction.Regularized(value + 1.0, Trials - value, SuccessProbability, 1 - SuccessProbability);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For 100 flips of a coin,
    /// <c>Quantile(0.975)</c> is 60.
    /// </summary>
    /// <param name="probability">From 0 to 1. 1 gives the largest value that can happen.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // the cumulative probability can round to 1 before the last value
        if (probability == 1) return SuccessProbability == 0 ? 0 : Trials;

        return Quantiles.FindWhole(probability, smallest: 0, CumulativeProbability, ProbabilityAbove, Probability);
    }

    /// <summary>Runs every trial, so the time it takes grows with the number of trials.</summary>
    public int Sample(Random random)
    {
        var successes = 0;
        for (var trial = 0; trial < Trials; trial++)
        {
            successes += _trial.Sample(random);
        }

        return successes;
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
