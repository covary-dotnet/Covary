using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    /// <summary>
    /// Grubbs' test of whether the value furthest from the mean comes from the same normal distribution as the others.
    /// A small p-value is a reason to find out how that value came about, and not a reason to delete it. Needs at least
    /// three values.
    /// </summary>
    /// <returns>
    /// $G$, how many sample standard deviations the furthest value is from the mean, and a two-sided p-value, which is
    /// a little too large unless it is small.
    /// </returns>
    /// <remarks>
    /// Correct a mistake if you find one. If not, report the result with the value and without it. If large values are
    /// common, the p-value is small far too often: for 20 values from an exponential distribution, it is 0.05 or less
    /// in about 42% of samples.
    /// <para>
    /// It looks for one outlier, and two can hide each other: for 10 values, it notices one that is 6 standard
    /// deviations too high in 92% of samples, and two of them in 4%.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The other values do not vary: their standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static HypothesisTestResult Grubbs(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        if (values.Length < 3) throw new ArgumentException("At least three values are required", nameof(values));

        var all = values.ToArray();

        // the mean of large values rounds, so the distances from it have a mean of their own. Take that away too
        var distances = DistancesFrom(values.Mean(), values);
        distances = DistancesFrom(distances.Mean(), distances);
        var furthest = Enumerable.Range(0, all.Length).MaxBy(i => Math.Abs(distances[i]));
        double[] others = [.. all.Where((_, i) => i != furthest)];

        var deviation = others.SampleStandardDeviation();
        if (Rounding.IsOnlyRounding(deviation, others.Mean()))
            throw new CalculationException(
                $"All values but {all[furthest]} are the same, so they do not show how far apart values usually are");

        // a new value minus the mean of n - 1 others has a variance of variance + variance / (n - 1), which makes this
        // the t-test of one value against the others. G is larger exactly when |t| is
        var t = DifferenceOfMeans([all[furthest]], others) / (deviation * Math.Sqrt(1 + 1.0 / others.Length));

        // any of the n values could have been the furthest, so add up their n p-values, as Bonferroni does
        var pValue = Math.Min(1, all.Length * TwoSidedT(t, others.Length - 1).PValue);

        return new HypothesisTestResult(Math.Abs(distances[furthest]) / values.SampleStandardDeviation(), pValue);
    }
}
