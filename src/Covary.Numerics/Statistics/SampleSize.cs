using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// How many people to ask, or values to measure, to know a proportion or a mean to within a margin. Draw them at
/// random, because asking more of the wrong people does not help.
/// </summary>
/// <remarks>
/// The sizes are for a sample that turns out as you guessed. Another sample can give a wider interval: for a mean from
/// 18 values, one in ten is at least 20% wider.
/// <para>
/// To notice a difference $d$ between two groups in 80% of studies (a power of 80%), with $p$ below 0.05, each group
/// needs about $16 \sigma^2 / d^2$ values, where $\sigma^2$ is the variance. For yes or no answers it is $q (1 - q)$,
/// where $q$ is the share who say yes. Before the study, choose the least $d$ that matters.
/// </para>
/// </remarks>
public static class SampleSize
{
    /// <summary>
    /// The fewest trials for which both ends of <see cref="ConfidenceInterval.ForProportion"/> are within the margin of
    /// the proportion. For a click rate near 3%, to within half a percentage point,
    /// <c>ForProportion(margin: 0.005, proportion: 0.03, confidence: 0.95)</c> is 5,209 visitors.
    /// </summary>
    /// <param name="margin">0.03 for 3 percentage points.</param>
    /// <param name="proportion">
    /// Your guess of the proportion, such as last month's. If you have none, use 0.5, which needs about the most.
    /// </param>
    /// <param name="confidence">Such as 0.95.</param>
    /// <remarks>
    /// The usual formula, $1.96^2 p (1 - p) / m^2$ for a proportion $p$ and a margin $m$, gives 4,472. It takes both
    /// ends to be equally far from the proportion, but for a small one the upper end is further away.
    /// </remarks>
    /// <exception cref="CalculationException">It is more than an int can hold.</exception>
    public static int ForProportion(double margin, double proportion, double confidence)
    {
        CheckInsideZeroToOne(margin, nameof(margin));
        CheckFromZeroToOne(proportion, nameof(proportion));
        CheckInsideZeroToOne(confidence, nameof(confidence));

        return Fewest(1, margin, trials =>
        {
            // near a proportion of 0 the upper end is further away than the lower, and near 1 the lower
            var interval = ConfidenceInterval.ClopperPearson(proportion * trials, trials, confidence);
            return Math.Max(interval.Upper - proportion, proportion - interval.Lower);
        });
    }

    /// <summary>
    /// The fewest values for which the confidence interval for their mean ends within the margin on each side. For a
    /// mean to within 2, <c>ForMean(margin: 2, standardDeviation: 10, confidence: 0.95)</c> is 99.
    /// </summary>
    /// <param name="margin">In the units of the values.</param>
    /// <param name="standardDeviation">
    /// Your guess of how far one value is from the mean, from earlier values. Twice as large needs up to 4 times as
    /// many values.
    /// </param>
    /// <param name="confidence">Such as 0.95.</param>
    /// <exception cref="CalculationException">It is more than an int can hold.</exception>
    public static int ForMean(double margin, double standardDeviation, double confidence)
    {
        CheckPositive(margin, nameof(margin));
        CheckPositive(standardDeviation, nameof(standardDeviation));
        CheckInsideZeroToOne(confidence, nameof(confidence));

        return Fewest(2, margin, count => ConfidenceInterval
            .Around(0, standardDeviation / Math.Sqrt(count), count - 1, confidence).Upper);
    }

    private static int Fewest(int least, double margin, Func<int, double> marginOf)
    {
        if (!(marginOf(int.MaxValue) <= margin))
            throw new CalculationException($"A margin of {margin} takes more than {int.MaxValue} values");

        // more values always make the interval narrower, so try the middle and keep the half with the answer
        var low = least;
        var high = int.MaxValue;
        while (low < high)
        {
            var middle = low + (high - low) / 2;
            if (marginOf(middle) <= margin)
                high = middle;
            else
                low = middle + 1;
        }

        return low;
    }
}
