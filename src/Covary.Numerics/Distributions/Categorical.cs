using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A choice between a few options with weights $w_i$, where option $i$ has the probability $w_i / \sum_j w_j$. Its
/// values are the positions 0, 1, 2 and so on, so <c>options[categorical.Sample(random)]</c> picks one of the options.
/// </summary>
/// <remarks>The time that a probability or a draw takes grows with the number of options.</remarks>
public sealed class Categorical
{
    private readonly double[] _probabilities;

    /// <param name="weights">
    /// One for each option, at least 0. They need not add up to 1: <c>[2, 5, 3]</c> is the same choice as
    /// <c>[0.2, 0.5, 0.3]</c>.
    /// </param>
    public Categorical(ReadOnlySpan<double> weights)
    {
        CheckValues(weights, nameof(weights));
        CheckNotNegative(weights, nameof(weights));

        var total = 0.0;
        foreach (var weight in weights) total += weight;

        if (total == 0 || !double.IsFinite(total))
            throw new ArgumentException(
                $"weights must have a finite total above 0, but it is {total}", nameof(weights));

        _probabilities = [.. weights];
        for (var i = 0; i < _probabilities.Length; i++)
        {
            _probabilities[i] /= total;
            Mean += i * _probabilities[i];
        }
    }

    /// <summary>The average position, which only has a meaning for options in order, such as 0 to 5 stars.</summary>
    public double Mean { get; }

    /// <summary>
    /// The variance of the position, $\sum_i p_i (i - \mu)^2$, where $p_i$ is the probability of option $i$ and $\mu$
    /// the mean.
    /// </summary>
    // the average squared distance from the mean
    public double Variance => _probabilities.Select((probability, i) => probability * (i - Mean) * (i - Mean)).Sum();

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    public double Probability(int value) => _probabilities.ElementAtOrDefault(value);

    /// <summary>The log of the probability. It is minus infinity for a value that cannot happen.</summary>
    public double LogProbability(int value) => Math.Log(Probability(value));

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < 0) return 0;
        if (value >= _probabilities.Length - 1) return 1;

        return Tails.CumulativeProbability(_probabilities, Mean, value);
    }

    /// <summary>The probability of more than this value. The value itself does not count.</summary>
    public double ProbabilityAbove(int value)
    {
        if (value < 0) return 1;
        if (value >= _probabilities.Length - 1) return 0;

        return Tails.ProbabilityAbove(_probabilities, Mean, value);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For weights of 0.2, 0.5 and 0.3,
    /// <c>Quantile(0.6)</c> is 1.
    /// </summary>
    /// <param name="probability">From 0 to 1. 1 gives the last option that can happen.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // the cumulative probability can round to 1 before the last value
        return probability == 1
            ? Array.FindLastIndex(_probabilities, share => share > 0)
            : Tails.Quantile(_probabilities, Mean, probability);
    }

    /// <summary>Draws one value.</summary>
    public int Sample(Random random)
    {
        // inverse transform sampling: lay the probabilities end to end from 0 to 1, and walk along them to a random
        // place
        // NextDouble can return 0 but never 1, so 1 - NextDouble() starts above 0, and an option without weight never
        // gets there
        var left = 1 - random.NextDouble();
        for (var value = 0; value < _probabilities.Length; value++)
        {
            left -= _probabilities[value];
            if (left <= 0) return value;
        }

        // the probabilities are rounded, and can add up to just below 1
        return Array.FindLastIndex(_probabilities, probability => probability > 0);
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
