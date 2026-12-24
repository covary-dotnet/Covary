using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// One trial, such as the flip of a coin. It gives 1 (success) with probability $p$, and 0 (failure) with probability
/// $1 - p$.
/// </summary>
public sealed record Bernoulli
{
    /// <param name="successProbability">The probability $p$ of a 1, from 0 to 1.</param>
    public Bernoulli(double successProbability)
    {
        CheckFromZeroToOne(successProbability, nameof(successProbability));

        SuccessProbability = successProbability;
    }

    /// <summary>The probability $p$ of a 1.</summary>
    public double SuccessProbability { get; }

    /// <summary>The mean, $p$.</summary>
    // the mean is the expected value, sum(value * probability) = 1 * p + 0 * (1 - p) = p
    public double Mean => SuccessProbability;

    /// <summary>The variance, $p(1 - p)$.</summary>
    // the variance is the average squared distance from the mean, where 1 is (1 - p) away and 0 is p away
    // variance = (1 - p)^2 * p + p^2 * (1 - p)
    //          = p * (1 - p) * ((1 - p) + p)
    //          = p * (1 - p), which is largest for a fair coin, at 1/4
    public double Variance => SuccessProbability * (1 - SuccessProbability);

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    public double Probability(int value) => value switch
    {
        1 => SuccessProbability,
        0 => 1 - SuccessProbability,
        _ => 0
    };

    /// <summary>The log of the probability, which is minus infinity for a value that cannot happen.</summary>
    public double LogProbability(int value) =>
        value == 0 ? LogOnePlus(-SuccessProbability) : Math.Log(Probability(value));

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value) => value switch
    {
        < 0 => 0,
        0 => 1 - SuccessProbability,
        _ => 1
    };

    /// <summary>The probability of more than this value. The value itself does not count.</summary>
    public double ProbabilityAbove(int value) => value switch
    {
        < 0 => 1,
        0 => SuccessProbability,
        _ => 0
    };

    /// <summary>
    /// The inverse of the cumulative distribution function: 0 if its <see cref="CumulativeProbability"/> is at least
    /// this probability, and 1 otherwise.
    /// </summary>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // with a success probability of 1e-20 the cumulative probability of 0 rounds to 1
        if (probability == 1) return SuccessProbability == 0 ? 0 : 1;

        return Quantiles.Reaches(CumulativeProbability(0), probability) ? 0 : 1;
    }

    /// <summary>Draws one value.</summary>
    public int Sample(Random random)
    {
        // NextDouble is equally likely to be anywhere from 0 to 1, so it is below 0.3 in 30% of draws
        // it can return 0 but never 1, so < is right at both ends: nothing is below 0, and everything is below 1
        return random.NextDouble() < SuccessProbability ? 1 : 0;
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
