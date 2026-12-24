using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

// the tests that say which of several groups differ
public static partial class HypothesisTest
{
    /// <summary>
    /// The Games-Howell test: which groups have different means, and by how much. It is <see cref="WelchT"/> for every
    /// pair, adjusted for the number of groups, so do not adjust its p-values again. Each group needs at least two
    /// values.
    /// </summary>
    /// <param name="groups">Two or more independent groups.</param>
    /// <param name="confidence">How often every interval contains its true difference at once, such as 0.95.</param>
    /// <returns>A comparison for each pair: 0 and 1, 0 and 2, ..., 1 and 2 and so on.</returns>
    /// <remarks>
    /// It does not need a small p-value from <see cref="WelchAnova"/> first. For many small groups the p-values are
    /// small a little too often: for 10 groups of 5, one or more is 0.05 or less in 7 to 8% of samples.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// A group does not vary: its standard deviation is at most 1e-15 of its mean.
    /// </exception>
    public static GroupComparison[] GamesHowell(ReadOnlySpan<double[]> groups, double confidence)
    {
        CheckSeveralGroups(groups, fewest: 2);
        CheckInsideZeroToOne(confidence, nameof(confidence));
        CheckEachVaries(groups);

        var range = new StudentizedRange(groups.Length);
        var comparisons = new List<GroupComparison>();
        for (var i = 0; i < groups.Length; i++)
        {
            for (var j = i + 1; j < groups.Length; j++)
            {
                var (standardError, degreesOfFreedom) = WelchError(groups[i], groups[j]);
                comparisons.Add(Compare(groups, i, j, range, standardError, degreesOfFreedom, confidence));
            }
        }

        return [.. comparisons];
    }

    /// <summary>
    /// Tukey's test, or HSD: which groups have different means, and by how much, if all have the same variance. Use
    /// <see cref="GamesHowell"/> unless you know that they do. It allows for the number of groups, so do not adjust its
    /// p-values again. Each group needs at least two values.
    /// </summary>
    /// <param name="groups">Two or more independent groups. If the sizes differ, this is the Tukey-Kramer test.</param>
    /// <param name="confidence">How often every interval contains its true difference at once, such as 0.95.</param>
    /// <returns>A comparison for each pair: 0 and 1, 0 and 2, ..., 1 and 2 and so on.</returns>
    /// <remarks>It does not need a small p-value from <see cref="OneWayAnova"/> first.</remarks>
    /// <exception cref="CalculationException">
    /// No group varies: the standard deviation within them is at most 1e-15 of the largest value.
    /// </exception>
    public static GroupComparison[] Tukey(ReadOnlySpan<double[]> groups, double confidence)
    {
        CheckSeveralGroups(groups, fewest: 2);
        CheckInsideZeroToOne(confidence, nameof(confidence));

        var (variance, degreesOfFreedom) = VarianceWithin(groups);
        if (Rounding.IsOnlyRounding(Math.Sqrt(variance), LargestSize(groups)))
            throw new CalculationException("The values within groups do not vary enough to compare");

        var range = new StudentizedRange(groups.Length);
        var comparisons = new List<GroupComparison>();
        for (var i = 0; i < groups.Length; i++)
        {
            for (var j = i + 1; j < groups.Length; j++)
            {
                var standardError = Math.Sqrt(variance / groups[i].Length + variance / groups[j].Length);
                comparisons.Add(Compare(groups, i, j, range, standardError, degreesOfFreedom, confidence));
            }
        }

        return [.. comparisons];
    }

    private static GroupComparison Compare(
        ReadOnlySpan<double[]> groups,
        int first,
        int second,
        StudentizedRange range,
        double standardError,
        double degreesOfFreedom,
        double confidence)
    {
        // if the k means are equal, no two of them are further apart than the largest and the smallest, so compare
        // every pair with the studentized range of k values. That range is over the deviation of one mean, and the
        // standard error of a difference is root(2) times that
        var difference = DifferenceOfMeans(groups[first], groups[second]);
        var deviation = standardError / Math.Sqrt(2);
        var pValue = range.ProbabilityAbove(Math.Abs(difference) / deviation, degreesOfFreedom);

        var margin = range.QuantileAbove(1 - confidence, degreesOfFreedom) * deviation;
        var interval = new ConfidenceInterval(difference - margin, difference + margin, confidence);

        return new GroupComparison(first, second, difference, interval, pValue);
    }
}
