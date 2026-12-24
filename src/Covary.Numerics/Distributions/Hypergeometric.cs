using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The number of successes $k$ in a sample of $n$ that is drawn without replacement, such as the aces in a hand of 5
/// cards. For $K$ successes in a population of $N$, $P(k) = \binom{K}{k} \binom{N-K}{n-k} / \binom{N}{n}$. With
/// replacement it is a <see cref="Binomial"/>.
/// </summary>
/// <remarks>
/// Create it with named arguments, as in <c>new Hypergeometric(population: 52, successes: 4, sampleSize: 5)</c>,
/// because some libraries take the failures in the population in place of its size. For probabilities, about 12 digits
/// are right, and 10 far out in the tails of a population of a billion.
/// </remarks>
public sealed record Hypergeometric
{
    /// <param name="population">The number of items to draw from. Must be above 0.</param>
    /// <param name="successes">The number of them that count as a success.</param>
    /// <param name="sampleSize">The number of items that are drawn.</param>
    public Hypergeometric(int population, int successes, int sampleSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(population);
        ArgumentOutOfRangeException.ThrowIfNegative(successes);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(successes, population);
        ArgumentOutOfRangeException.ThrowIfNegative(sampleSize);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(sampleSize, population);

        Population = population;
        Successes = successes;
        SampleSize = sampleSize;
    }

    /// <summary>The size of the population, $N$.</summary>
    public int Population { get; }

    /// <summary>The number of successes in the population, $K$.</summary>
    public int Successes { get; }

    /// <summary>The number that are drawn, $n$.</summary>
    public int SampleSize { get; }

    // a sample larger than the number of failures must have some successes: 5 of 3 black and 4 red balls have 2 red
    private int Min => Math.Max(0, SampleSize - (Population - Successes));
    private int Max => Math.Min(SampleSize, Successes);

    /// <summary>The mean, $ns$ for a share of successes $s = K / N$.</summary>
    // each item drawn is a success with probability SuccessShare, and the mean of a sum is the sum of the means
    public double Mean => SampleSize * SuccessShare;

    /// <summary>The variance, $ns(1 - s)(N - n) / (N - 1)$ for a share of successes $s = K / N$.</summary>
    // that of a Binomial, times the finite population correction, (N - n) / (N - 1). It is 0 when everything is drawn
    // for a population of 1 the share is 0 or 1, so any number below the line gives the right 0
    public double Variance =>
        Mean * (1 - SuccessShare) * (Population - SampleSize) / Math.Max(Population - 1, 1);

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    private double SuccessShare => Successes / (double)Population;

    /// <summary>The probability mass function: the probability of exactly this many successes.</summary>
    public double Probability(int value) => Math.Exp(LogProbability(value));

    /// <summary>
    /// The log of the probability, even where the probability rounds to 0. It is minus infinity for a value that cannot
    /// happen.
    /// </summary>
    public double LogProbability(int value)
    {
        if (value < Min || value > Max) return double.NegativeInfinity;

        // probability = (K choose k) * ((N - K) choose (n - k)) / (N choose n), for K successes among N items
        // decide for each item with the flip of a coin whether it is in the sample. If n are, all samples of n are
        // equally likely, so probability = P(k of the K) * P(n - k of the others) / P(n of all N), for any coin
        // with one that takes n of the N on average, no part gets too small for a double
        var coin = SampleSize / (double)Population;

        return new Binomial(Successes, coin).LogProbability(value)
            + new Binomial(Population - Successes, coin).LogProbability(SampleSize - value)
            - new Binomial(Population, coin).LogProbability(SampleSize);
    }

    /// <summary>The cumulative distribution function: the probability of this many successes or fewer.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < Min) return 0;
        if (value >= Max) return 1;

        return Tails.CumulativeProbability(Probabilities(), Mean, value);
    }

    /// <summary>
    /// The probability of more than this many successes. The value itself does not count, so for 2 aces or more, ask
    /// for <c>ProbabilityAbove(1)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        if (value < Min) return 1;
        if (value >= Max) return 0;

        return Tails.ProbabilityAbove(Probabilities(), Mean, value);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability. For the aces among 5 cards,
    /// <c>Quantile(0.95)</c> is 1.
    /// </summary>
    /// <param name="probability">From 0 to 1. 1 gives the largest value that can happen.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // the cumulative probability can round to 1 before the last value
        return probability == 1 ? Max : Tails.Quantile(Probabilities(), Mean, probability);
    }

    /// <summary>Draws the items one by one, so the time it takes grows with the size of the sample.</summary>
    public int Sample(Random random)
    {
        var successes = 0;
        for (var drawn = 0; drawn < SampleSize; drawn++)
        {
            // the next item is one of the Population - drawn that are left, all equally likely
            if (random.NextDouble() * (Population - drawn) < Successes - successes) successes++;
        }

        return successes;
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The probability mass function at 0, 1, 2 and so on, up to where the rest are or round to 0.</summary>
    private IEnumerable<double> Probabilities()
    {
        for (var value = 0; value < Min; value++) yield return 0;

        for (var value = Min; value <= Max; value++)
        {
            var probability = Probability(value);

            // past the mean the probabilities only fall, so once one rounds to 0 the rest do too
            if (value > Mean && probability == 0) yield break;

            yield return probability;
        }
    }
}
