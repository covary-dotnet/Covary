using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A whole number from $a$ to $b$, with both ends included, where each has the probability $1 / (b - a + 1)$. The roll
/// of a fair die goes from 1 to 6.
/// </summary>
public sealed record DiscreteUniform
{
    /// <param name="min">The smallest value, $a$.</param>
    /// <param name="max">The largest value, $b$, which can also happen.</param>
    public DiscreteUniform(int min, int max)
    {
        if (max < min)
            throw new ArgumentOutOfRangeException(nameof(max), max, $"max must not be below min, which is {min}");

        Min = min;
        Max = max;
    }

    /// <summary>The smallest value, $a$.</summary>
    public int Min { get; }

    /// <summary>The largest value, $b$.</summary>
    public int Max { get; }

    // 1 to 6 is 6 - 1 + 1 = 6 values, because both ends count
    // every int together makes 2^32 values, which an int cannot hold but a long can
    private long Count => (long)Max - Min + 1;

    /// <summary>The mean, $(a + b) / 2$.</summary>
    // the values pair up around the middle: on a die, 1 + 6 = 2 + 5 = 3 + 4 = 7, so the average is 7 / 2
    public double Mean => ((double)Min + Max) / 2;

    /// <summary>The variance, $((b - a + 1)^2 - 1) / 12$.</summary>
    public double Variance
    {
        get
        {
            // moving every value by the same amount does not change how spread out they are, so use 1 to n
            // variance = average of the squares - square of the average
            //          = (n + 1) * (2 * n + 1) / 6 - ((n + 1) / 2)^2
            //          = (n^2 - 1) / 12
            // on a die, the squares 1, 4, 9, 16, 25 and 36 average 91/6, and 91/6 - 3.5^2 = 35/12
            var n = (double)Count;

            return (n * n - 1) / 12;
        }
    }

    /// <summary>The square root of the variance.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability mass function: the probability of exactly this value.</summary>
    public double Probability(int value) => value < Min || value > Max ? 0 : 1.0 / Count;

    /// <summary>The log of the probability, which is minus infinity for a value that cannot happen.</summary>
    public double LogProbability(int value) => Math.Log(Probability(value));

    /// <summary>The cumulative distribution function: the probability of this value or less.</summary>
    public double CumulativeProbability(int value)
    {
        if (value < Min) return 0;
        if (value > Max) return 1;

        // each value from Min up to this one adds 1 / Count
        // counting them and dividing once rounds once, and at Max it is Count / Count, which is exactly 1
        var valuesSoFar = (long)value - Min + 1;

        return valuesSoFar / (double)Count;
    }

    /// <summary>
    /// The probability of more than this value. The value itself does not count, so for 5 or more on a die, ask for
    /// <c>ProbabilityAbove(4)</c>.
    /// </summary>
    public double ProbabilityAbove(int value)
    {
        if (value < Min) return 1;
        if (value > Max) return 0;

        // above 4 on a die are 5 and 6, which is 6 - 4 = 2 values
        return ((long)Max - value) / (double)Count;
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the smallest value whose
    /// <see cref="CumulativeProbability"/> is at least this probability.
    /// </summary>
    /// <param name="probability">From 0 to 1. On a die, 0 gives 1 and 1 gives 6.</param>
    public int Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // 0.4 of the 6 values on a die is 2.4 of them, so 2 are not enough and 3 are. For 0.5, exactly 3 are enough
        // the product is rounded, so ask CumulativeProbability whether the whole part of it is enough
        var valuesSoFar = (long)(probability * Count);
        var value = (int)Math.Max(Min, Min + valuesSoFar - 1);

        return Quantiles.Reaches(CumulativeProbability(value), probability) ? value : value + 1;
    }

    /// <summary>Draws one value.</summary>
    public int Sample(Random random)
    {
        // the upper end of NextInt64 is left out, so go one past Max. For int.MaxValue, only a long has room for that
        return (int)random.NextInt64(Min, (long)Max + 1);
    }

    /// <summary>Draws this many independent values.</summary>
    public int[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
