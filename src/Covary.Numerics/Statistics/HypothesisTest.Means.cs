using System.Numerics.Tensors;
using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    /// <summary>
    /// Student's one-sample t-test of whether a population has this mean. Needs at least two values.
    /// </summary>
    /// <returns>
    /// $t = (\bar{x} - \mu) / (s / \sqrt{n})$, which is the sample mean minus this mean in standard errors, and a
    /// two-sided p-value.
    /// </returns>
    /// <remarks>
    /// The t-tests are two-sided and assume normal distributions. For other shapes the p-value is approximate, and gets
    /// closer with more values. For a one-sided p-value, predict the sign of $t$ before you see the values. Then it is
    /// <c>NullDistribution.ProbabilityAbove(Statistic)</c> if you predicted a positive $t$, or
    /// <c>NullDistribution.CumulativeProbability(Statistic)</c> for a negative one.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary: their standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static HypothesisTestResult<StudentT> OneSampleT(ReadOnlySpan<double> values, double mean)
    {
        CheckFinite(mean, nameof(mean));

        var sampleMean = values.Mean();
        var deviation = values.SampleStandardDeviation();
        if (Rounding.IsOnlyRounding(deviation, sampleMean))
            throw new CalculationException("values do not vary enough to test their mean");

        // the mean of n values has a standard error of deviation / root(n)
        // for a deviation of 10 and 25 values that is 2, so a sample mean of 52 is t = 1 above a mean of 50
        var t = DifferenceOfMeans(values, [mean]) / (deviation / Math.Sqrt(values.Length));

        return TwoSidedT(t, values.Length - 1);
    }

    /// <summary>
    /// The paired t-test of whether the differences <c>first[i] - second[i]</c> have a mean of 0, such as one person
    /// before and after a treatment. Needs at least two pairs.
    /// </summary>
    /// <returns>$t$, which is the mean difference in standard errors, and a two-sided p-value.</returns>
    /// <remarks>
    /// Assumes that the differences have a normal distribution. The values themselves can have any. For how large the
    /// mean difference is, give the differences to <see cref="ConfidenceInterval.ForMean"/>.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Every pair has the same difference: the differences have a standard deviation of at most 1e-15 of the largest
    /// value, or of the mean difference.
    /// </exception>
    public static HypothesisTestResult<StudentT> PairedT(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        CheckPairs(first, second);
        if (first.Length < 2) throw new ArgumentException("At least two pairs are required", nameof(first));

        // people differ from each other, often by more than a treatment changes them. Subtracting leaves that out
        var differences = new double[first.Length];
        Entries.Subtract(first, second, differences);

        // 1000.1 - 1000 has the rounding error of 1000, so compare with the values and not with the differences
        var largest = Math.MaxMagnitude(TensorPrimitives.MaxMagnitude(first), TensorPrimitives.MaxMagnitude(second));
        if (Rounding.IsOnlyRounding(differences.SampleStandardDeviation(), largest))
            throw new CalculationException("The differences between first and second do not vary enough to test");

        return OneSampleT(differences, mean: 0);
    }

    /// <summary>
    /// Welch's t-test, the one to use for two independent groups: whether two populations have the same mean. Unlike
    /// <see cref="PooledT"/>, it does not assume that they have the same variance. Each group needs at least two
    /// values.
    /// </summary>
    /// <returns>$t$, which is the first mean minus the second in standard errors, and a two-sided p-value.</returns>
    /// <remarks>For how large the difference is, see <see cref="ConfidenceInterval.ForDifferenceOfMeans"/>.</remarks>
    /// <exception cref="CalculationException">
    /// Neither group varies: both standard deviations are at most 1e-15 of the mean of the group.
    /// </exception>
    public static HypothesisTestResult<StudentT> WelchT(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        CheckGroups(first, second);

        var (standardError, degreesOfFreedom) = WelchError(first, second);

        return TwoSidedT(DifferenceOfMeans(first, second) / standardError, degreesOfFreedom);
    }

    /// <summary>
    /// Student's t-test of whether two populations have the same mean, if they have the same variance. Use
    /// <see cref="WelchT"/> unless you know that they do. Each group needs at least two values.
    /// </summary>
    /// <returns>$t$, which is the first mean minus the second in standard errors, and a two-sided p-value.</returns>
    /// <remarks>
    /// If the smaller group varies more, the p-value is small too often: for 20 values of standard deviation 1 and 10
    /// of 3, it is 0.05 or less in about 15% of samples.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Neither group varies: both standard deviations are at most 1e-15 of the mean of the group.
    /// </exception>
    public static HypothesisTestResult<StudentT> PooledT(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        CheckGroups(first, second);

        // both groups estimate the same variance, so pool them, weighted by their degrees of freedom
        // the sum of squares is (n1 - 1) * variance1 + (n2 - 1) * variance2, with n1 + n2 - 2 degrees of freedom
        var degreesOfFreedom = first.Length + second.Length - 2;
        var sumOfSquares = (first.Length - 1) * first.SampleVariance() + (second.Length - 1) * second.SampleVariance();
        var variance = sumOfSquares / degreesOfFreedom;

        var standardError = Math.Sqrt(variance / first.Length + variance / second.Length);

        return TwoSidedT(DifferenceOfMeans(first, second) / standardError, degreesOfFreedom);
    }

    /// <summary>
    /// Welch's analysis of variance: whether two or more populations have the same mean. It is <see cref="WelchT"/> for
    /// more groups, and does not assume that they have the same variance. Each group needs at least two values.
    /// </summary>
    /// <returns>
    /// $F$, how far the means are apart compared with their standard errors, near 1 if they are equal, and its p-value.
    /// </returns>
    /// <remarks>
    /// To see which groups differ, use <see cref="GamesHowell"/>. Assumes normal distributions, and that matters most
    /// for small groups of very different sizes. With many small groups the p-value is small a little too often: for 10
    /// groups of 5 it is 0.05 or less in about 8% of samples.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// A group does not vary: its standard deviation is at most 1e-15 of its mean.
    /// </exception>
    public static HypothesisTestResult<FisherF> WelchAnova(ReadOnlySpan<double[]> groups)
    {
        CheckSeveralGroups(groups, fewest: 2);
        CheckEachVaries(groups);

        // the mean of n values has a variance of variance / n. Weight each mean by 1 over that, so that the ones we
        // know best count most, both in the mean of all groups and in the spread around it
        double[] weights = [.. groups.ToArray().Select(group => group.Length / group.SampleVariance())];
        var totalWeight = weights.Sum();
        double MeanOfAll(IEnumerable<double> of) => weights.Zip(of, (weight, m) => weight * m).Sum() / totalWeight;

        // only the distances between the means count, so measure each from the mean of all, as in DifferenceOfMeans
        // the mean of one group would not do: a single value far away can move it far from all the others
        var middle = MeanOfAll(groups.ToArray().Select(group => group.Mean()));
        double[] means = [.. groups.ToArray().Select(group => MeanFrom(middle, group))];
        var mean = MeanOfAll(means);
        var spread = weights.Zip(means, (weight, m) => weight * Math.Pow(m - mean, 2)).Sum() / (groups.Length - 1);

        // the weights are estimates too. Welch (1951) worked out what that adds, for k groups:
        // uncertainty = sum_groups((1 - weight / totalWeight)^2 / (n - 1))
        var uncertainty = 0.0;
        for (var i = 0; i < groups.Length; i++)
        {
            uncertainty += Math.Pow(1 - weights[i] / totalWeight, 2) / (groups[i].Length - 1);
        }

        var k = (double)groups.Length;
        var f = spread / (1 + 2 * (k - 2) / (k * k - 1) * uncertainty);
        var degreesOfFreedom = (k * k - 1) / (3 * uncertainty);

        return AboveF(f, new FisherF(k - 1, degreesOfFreedom));
    }

    /// <summary>
    /// The one-way analysis of variance (ANOVA) that textbooks teach: whether two or more populations have the same
    /// mean, if they have the same variance. Use <see cref="WelchAnova"/> unless you know that they do. Each group
    /// needs at least two values.
    /// </summary>
    /// <returns>
    /// $F$, the variance between the groups over the variance within them, near 1 if the means are equal, and its
    /// p-value.
    /// </returns>
    /// <remarks>
    /// To see which groups differ, use <see cref="Tukey"/>. If the smallest group varies most, the p-value is small too
    /// often: for groups of 20, 20 and 10 with standard deviations of 1, 1 and 3, it is 0.05 or less in about 17% of
    /// samples. Assumes normal distributions, but other shapes matter little.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// No group varies: the standard deviation within them is at most 1e-15 of the largest value.
    /// </exception>
    public static HypothesisTestResult<FisherF> OneWayAnova(ReadOnlySpan<double[]> groups)
    {
        CheckSeveralGroups(groups, fewest: 2);

        // the variance within the groups, each around its own mean:
        // sum_groups((n - 1) * variance of the group) / sum_groups(n - 1)
        var (within, degreesWithin) = VarianceWithin(groups);
        if (Rounding.IsOnlyRounding(Math.Sqrt(within), LargestSize(groups)))
            throw new CalculationException("The values within groups do not vary enough to compare");

        // the variance between the k groups: how far their means are from the mean of all values. If the populations
        // have the same mean, the mean of n values still varies by chance, with a variance of variance / n
        // so sum_groups(n * (mean of the group - mean)^2) / (k - 1) estimates the same variance as within does
        double[] values = [.. groups.ToArray().SelectMany(group => group)];

        // near 1e12 a double rounds a mean to about 1e-4. So measure every mean from the middle of all values, which
        // changes no distance between them. That of all values is then 0, but for the rounding of the middle
        var middle = values.Mean();
        var mean = MeanFrom(middle, values);
        var degreesBetween = groups.Length - 1;
        var between = groups.ToArray().Sum(group => group.Length * Math.Pow(MeanFrom(middle, group) - mean, 2))
                      / degreesBetween;

        // so f is near 1 if the means are equal, and larger if they are not. [1, 2, 3] and [3, 4, 5] have the
        // variance 1 within and (3 * (2 - 3)^2 + 3 * (4 - 3)^2) / 1 = 6 between, so f = 6
        var f = between / within;

        return AboveF(f, new FisherF(degreesBetween, degreesWithin));
    }

    /// <summary>
    /// A permutation test of whether two groups come from the same population. It shuffles the values between them and
    /// compares the means, without assuming a shape.
    /// </summary>
    /// <returns>
    /// The first mean minus the second, and a two-sided p-value, at least $1 / (n + 1)$ for $n$ shuffles.
    /// </returns>
    /// <remarks>
    /// To compare only the means, use <see cref="WelchT"/>. If the means are equal but the variances are not, this
    /// p-value can be small too often, as for <see cref="PooledT"/>. Whole numbers up to $2^{53}$, such as microseconds
    /// since 1970, are compared exactly. For other values, differences count as equal if they are within 4 gaps between
    /// doubles at the largest value, plus 1e-14 of half the range.
    /// </remarks>
    public static HypothesisTestResult Permutation(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second, Random random, int shuffles = 9_999)
    {
        CheckValues(first, nameof(first));
        CheckValues(second, nameof(second));
        ArgumentOutOfRangeException.ThrowIfLessThan(shuffles, 1);

        // 0.1 + 0.2 + 0.3 and 0.3 + 0.2 + 0.1 differ in the last digit, so count in whole units, which add up exactly
        // the largest value is 2^60 to 2^61 of them. It has 53 binary digits, so its last one is worth 2^8 units
        // if every value is 0, any exponent leaves them 0
        double[] pooled = [.. first, .. second];
        var exponent = 60 - Math.ILogB(pooled.Max(value => Math.Abs(value)));
        long[] units = [.. pooled.Select(value => (long)Math.Round(Math.ScaleB(value, exponent)))];

        // mean1 - mean2 = sum1 / n1 - (total - sum1) / n2 = (n * sum1 - n1 * total) / (n1 * n2)
        // the last division is the same for every split, so leave it out until the end
        var split = first.Length;
        var divisor = (Int128)split * second.Length;
        var total = Sum(units);
        Int128 Difference() => units.Length * Sum(units.AsSpan(0, split)) - split * total;

        var observed = Difference();
        var largestTie = Int128.Abs(observed) - (Int128)(RoundingOfDifferences(pooled, units) * (double)divisor);

        // under the null hypothesis, every way to split the values between the groups was equally likely
        var pValue = ShareAsExtreme(shuffles, () =>
        {
            random.Shuffle(units);

            return Int128.Abs(Difference()) >= largestTie;
        });

        return new HypothesisTestResult(Math.ScaleB((double)observed / (double)divisor, -exponent), pValue);
    }

    /// <summary>How far rounding of the values can move two equal differences of means apart, in units.</summary>
    private static double RoundingOfDifferences(double[] values, long[] units)
    {
        // every whole number up to 2^53 is a double
        if (values.All(value => double.IsInteger(value) && Math.Abs(value) <= 1L << 53)) return 0;

        // if each value is off by at most r, so is each mean. A difference is off by 2r, and two of them by 4r
        // 0.1 rounds by half a gap between doubles, and 0.1 + 0.2 by up to a whole one, which is 2^8 units
        // 72.3 - 70.1 has the rounding of the larger numbers. 1e-14 of the largest distance leaves room for that
        var halfRange = (units.Max() - units.Min()) / 2.0;

        return 4 * 256 + 1e-14 * halfRange;
    }

    private static Int128 Sum(ReadOnlySpan<long> values)
    {
        Int128 sum = 0;
        foreach (var value in values) sum += value;

        return sum;
    }

    /// <summary>The mean of the first group minus that of the second, right also where both are large.</summary>
    internal static double DifferenceOfMeans(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        // near 1e12 a double rounds a mean to about 1e-4, and the subtraction would keep that error
        // so first move all values by the same amount, to around 0, where a mean keeps its digits
        var middle = first.Mean();

        return MeanFrom(middle, first) - MeanFrom(middle, second);
    }

    /// <summary>How far the mean of the values is above the origin, to the last digit if it is close.</summary>
    private static double MeanFrom(double origin, ReadOnlySpan<double> values) =>
        DistancesFrom(origin, values).Mean();

    /// <summary>How far each value is above the origin, which is exact if they are close.</summary>
    private static double[] DistancesFrom(double origin, ReadOnlySpan<double> values)
    {
        var distances = new double[values.Length];
        for (var i = 0; i < distances.Length; i++) distances[i] = values[i] - origin;

        return distances;
    }

    /// <summary>The standard error of the difference between two means, and its degrees of freedom.</summary>
    internal static (double StandardError, double DegreesOfFreedom) WelchError(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        // a mean of n values has a variance of variance / n, and the errors of the two means are independent
        // so the variance of their difference is the sum of both
        var varianceOfFirst = first.SampleVariance() / first.Length;
        var varianceOfSecond = second.SampleVariance() / second.Length;

        // the variances are estimated, so t is close to a StudentT. With a and b for the two variances above, it has
        // (a + b)^2 / (a^2 / (n1 - 1) + b^2 / (n2 - 1)) degrees of freedom (the Welch-Satterthwaite equation)
        // divide through by (a + b)^2, and only the share that comes from each group is left
        // two groups of 10 with equal shares have 1 / (0.25 / 9 + 0.25 / 9) = 18
        var share = varianceOfFirst / (varianceOfFirst + varianceOfSecond);
        var degreesOfFreedom = 1 / (share * share / (first.Length - 1)
                                    + (1 - share) * (1 - share) / (second.Length - 1));

        return (Math.Sqrt(varianceOfFirst + varianceOfSecond), degreesOfFreedom);
    }

    /// <summary>The variance within the groups, estimated from all of them together.</summary>
    private static (double Variance, int DegreesOfFreedom) VarianceWithin(ReadOnlySpan<double[]> groups)
    {
        // each group estimates its own mean, which costs it a degree of freedom
        var sumOfSquares = 0.0;
        var degreesOfFreedom = 0;
        foreach (var group in groups)
        {
            sumOfSquares += (group.Length - 1) * group.SampleVariance();
            degreesOfFreedom += group.Length - 1;
        }

        return (sumOfSquares / degreesOfFreedom, degreesOfFreedom);
    }

    internal static HypothesisTestResult<FisherF> AboveF(double f, FisherF distribution) =>
        new(f, distribution.ProbabilityAbove(f), distribution);

    internal static void CheckGroups(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        if (first.Length < 2) throw new ArgumentException("At least two values are required", nameof(first));
        if (second.Length < 2) throw new ArgumentException("At least two values are required", nameof(second));
        CheckFinite(first, nameof(first));
        CheckFinite(second, nameof(second));

        if (Rounding.IsOnlyRounding(first.SampleStandardDeviation(), first.Mean()) &&
            Rounding.IsOnlyRounding(second.SampleStandardDeviation(), second.Mean()))
            throw new CalculationException("first and second do not vary enough to compare");
    }

    internal static HypothesisTestResult<StudentT> TwoSidedT(double t, double degreesOfFreedom)
    {
        // the curve is the same on both sides of 0, so double the area beyond t
        var distribution = new StudentT(degreesOfFreedom);

        return new(t, 2 * distribution.ProbabilityAbove(Math.Abs(t)), distribution);
    }
}
