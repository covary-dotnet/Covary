using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number of successes in $n$ trials, when their probability $p$ is not known exactly, or varies from group to
/// group: $p \sim \mathrm{Beta}(a, b)$, and then $k \sim \mathrm{Binomial}(n, p)$. With a <see cref="Beta"/> posterior
/// for $p$, it predicts the next trials.
/// </summary>
/// <remarks>
/// After 7 heads and 3 tails and a uniform prior, <c>new BetaBinomial(5, new Beta(7 + 1, 3 + 1))</c> is the number of
/// heads in the next 5 flips. All the trials share one draw of $p$, so the counts vary more than those of a
/// <see cref="Binomial"/>.
/// <para>
/// For probabilities, about 12 digits are right. The time for a cumulative probability or a quantile grows with the
/// number of trials.
/// </para>
/// </remarks>
public sealed record BetaBinomial
{
    /// <param name="trials">At least 0.</param>
    /// <param name="successProbability">What is known about the probability of success.</param>
    public BetaBinomial(int trials, Beta successProbability)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(trials);
        ArgumentNullException.ThrowIfNull(successProbability);

        Trials = trials;
        SuccessProbability = successProbability;
    }

    /// <summary>The number of trials $n$.</summary>
    public int Trials { get; }

    /// <summary>What is known about the probability of success $p$.</summary>
    public Beta SuccessProbability { get; }

    /// <summary>The mean, $na / (a + b)$.</summary>
    // each trial succeeds with probability E(p), and the mean of a sum is the sum of the means
    public double Mean => Trials * SuccessProbability.Mean;

    /// <summary>The variance, $nab(a + b + n) / ((a + b)^2 (a + b + 1))$.</summary>
    // given p, the count has the mean n * p and the variance n * p * (1 - p). The law of total variance adds the
    // average of that variance to the variance of that mean, which is n^2 * var(p)
    // with E(p * (1 - p)) = E(p) * (1 - E(p)) - var(p), this is a binomial variance and n * (n - 1) * var(p)
    public double Variance
    {
        get
        {
            var (a, b) = (SuccessProbability.A, SuccessProbability.B);

            return Mean * (b / (a + b)) + Trials * (Trials - 1.0) * SuccessProbability.Variance;
        }
    }

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this many successes.</summary>
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability, even where the probability rounds to 0. It is minus infinity for a value that cannot
    /// happen.
    /// </summary>
    public double LogProbability(int value)
    {
        if (value < 0 || value > Trials) return double.NegativeInfinity;

        // Bayes' theorem says posterior(p) = binomial(k; p) * prior(p) / P(k), so P(k) = binomial * prior / posterior
        // the posterior is a Beta(a + k, b + n - k), and this holds for every p. At its mean, no part gets too small
        var (a, b) = (SuccessProbability.A, SuccessProbability.B);
        var failures = Trials - value;
        var p = (a + value) / (a + b + Trials);
        var oneMinusP = (b + failures) / (a + b + Trials);

        return Binomial.LogProbability(value, failures, p, oneMinusP)
            + BetaFunction.LogDensityTimesBothSides(a, b, p, oneMinusP)
            - BetaFunction.LogDensityTimesBothSides(a + value, b + failures, p, oneMinusP);
    }

    /// <summary>The cumulative distribution function: the probability of this many successes or fewer.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < 0) return 0;
        if (value >= Trials) return 1;

        return Tails.CumulativeProbability(Probabilities(), Mean, value);
    }

    /// <summary>
    /// The probability of more than this many successes. The value itself does not count, so for 5 successes or more,
    /// ask for <c>ProbabilityAbove(4)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        if (value < 0) return 1;
        if (value >= Trials) return 0;

        return Tails.ProbabilityAbove(Probabilities(), Mean, value);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For 100 flips of a coin with a
    /// <c>Beta(8, 4)</c>, <c>Quantile(0.975)</c> is 90, and with a probability of exactly 2/3 it is 76.
    /// </summary>
    /// <param name="probability">From 0 to 1. 1 gives Trials.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // the cumulative probability can round to 1 before the last value
        return probability == 1 ? Trials : Tails.Quantile(Probabilities(), Mean, probability);
    }

    /// <summary>Runs every trial, so the time it takes grows with the number of trials.</summary>
    public int Sample(Random random) => new Binomial(Trials, SuccessProbability.Sample(random)).Sample(random);

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    private IEnumerable<double> Probabilities() => Enumerable.Sequence(0, Trials, step: 1).Select(Probability);
}
