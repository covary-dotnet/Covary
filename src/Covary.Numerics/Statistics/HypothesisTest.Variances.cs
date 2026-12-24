using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    /// <summary>
    /// The chi-squared test of whether a population has this variance. Use it only if you know that the population is
    /// normal, because it goes badly wrong for other shapes, however many values there are. Needs at least two values.
    /// </summary>
    /// <returns>
    /// The sum of the squared distances from the mean over this variance, $\sum_i (x_i - \bar{x})^2 / \sigma^2$, and a
    /// two-sided p-value.
    /// </returns>
    /// <remarks>
    /// For 50 values from an exponential distribution that has this variance, the p-value is 0.05 or less in about 30%
    /// of samples. To compare the variances of groups, use <see cref="Levene"/>, which works for other shapes too.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary: their standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static HypothesisTestResult<ChiSquared> OneSampleVariance(ReadOnlySpan<double> values, double variance)
    {
        CheckPositive(variance, nameof(variance));

        var deviation = values.SampleStandardDeviation();
        if (Rounding.IsOnlyRounding(deviation, values.Mean()))
            throw new CalculationException("values do not vary enough to test their variance");

        // for n normal values, sum_i((value_i - mean)^2) / variance is a ChiSquared with n - 1 degrees of freedom
        var degreesOfFreedom = values.Length - 1;
        var chiSquared = degreesOfFreedom * values.SampleVariance() / variance;

        // the curve is not symmetric, so take the smaller tail, and double it for the other side
        var distribution = new ChiSquared(degreesOfFreedom);
        var smallerTail = Math.Min(
            distribution.CumulativeProbability(chiSquared), distribution.ProbabilityAbove(chiSquared));

        return new(chiSquared, 2 * smallerTail, distribution);
    }

    /// <summary>
    /// Levene's test of whether two or more populations have the same variance, with medians (the Brown-Forsythe test).
    /// It also works if they are not normal, where the $F$ test and Bartlett's test go badly wrong. Each group needs at
    /// least three values.
    /// </summary>
    /// <returns>
    /// $F$, the variance between the groups over the variance within them, of the distances from the medians, and its
    /// p-value.
    /// </returns>
    /// <remarks>
    /// The p-value is approximate, and close from about 10 values in each group. For two groups of 5 it is 0.05 or less
    /// in only about 0.5% of samples.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The distances from the medians do not vary: their standard deviation within the groups is at most 1e-15 of the
    /// largest value.
    /// </exception>
    public static HypothesisTestResult<FisherF> Levene(ReadOnlySpan<double[]> groups)
    {
        CheckSeveralGroups(groups, fewest: 3);

        // a group that varies more has values further from its median, so compare the mean distances. Means are close
        // to normal even if the values are not, and that is why the shape matters little
        var distances = new double[groups.Length][];
        for (var i = 0; i < groups.Length; i++)
        {
            // halfway between two large values rounds, so the distances from it have a median of their own
            var fromMedian = DistancesFrom(groups[i].Median(), groups[i]);
            var rest = fromMedian.Median();
            distances[i] = [.. fromMedian.Select(distance => Math.Abs(distance - rest))];
        }

        // the distances have the rounding error of the values, so compare with the values
        if (Rounding.IsOnlyRounding(Math.Sqrt(VarianceWithin(distances).Variance), LargestSize(groups)))
            throw new CalculationException("The distances from the medians of groups do not vary enough to compare");

        return OneWayAnova(distances);
    }
}
