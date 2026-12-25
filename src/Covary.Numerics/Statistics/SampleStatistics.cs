using System.Numerics;
using System.Runtime.InteropServices;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// Descriptive statistics: the mean, the median, quantiles (percentiles) and variance of a sample, and the correlation
/// of pairs of values. For a confidence interval for the mean, see <see cref="ConfidenceInterval.ForMean"/>. For a
/// line through the pairs, see <see cref="Regression.LinearRegression"/>.
/// </summary>
/// <remarks>
/// Call them on an array, as in <c>values.Mean()</c>. For a List, write <c>values.ToArray().Mean()</c>.
/// </remarks>
public static class SampleStatistics
{
    // T can be any kind of number, such as int for dice or double for heights. The maths is done in doubles, once
    // Distance has turned the values into them
    extension<T>(ReadOnlySpan<T> values) where T : INumber<T>
    {
        /// <summary>The arithmetic mean, or average.</summary>
        public double Mean() => Mean(values, nameof(values));

        /// <summary>The middle value once sorted, or halfway between the middle two if the count is even.</summary>
        public double Median()
        {
            // the mean of 1, 2, 3, 4, 5 is 3, and so is the median. Change the 5 to 500, and the mean becomes 102
            // the median is still 3, because it only uses the order, and 500 is still the last in line
            return values.Quantile(0.5);
        }

        /// <summary>
        /// The quantile, or percentile: the value a fraction of the way through the sorted values, so 0.25 gives the
        /// lower quartile, or 25th percentile. Between two neighbouring values it draws a straight line (linear
        /// interpolation), as NumPy and R do by default.
        /// </summary>
        public double Quantile(double probability)
        {
            CheckValues(values, nameof(values));
            CheckFromZeroToOne(probability, nameof(probability));

            // sort a copy, so the caller's values stay in their order
            var sorted = values.ToArray();
            Array.Sort(sorted);

            // n values have n - 1 gaps between them, and the probability says how far along those gaps to go
            // for 10, 20, 30, 40 and 0.25, position = 0.25 * 3 = 0.75, so go 0.75 of the way from 10 to 20: 17.5
            var position = probability * (sorted.Length - 1);
            var index = (int)position;
            var below = double.CreateChecked(sorted[index]);
            var above = double.CreateChecked(sorted[Math.Min(index + 1, sorted.Length - 1)]);

            var quantile = below + (position - index) * (above - below);
            CheckNoOverflow(quantile, nameof(values));

            return quantile;
        }

        /// <summary>
        /// The variance of a whole population of $n$ values, $\sum_i (x_i - \bar{x})^2 / n$, such as the marks of
        /// everyone in a class.
        /// </summary>
        public double PopulationVariance()
        {
            // variance = sum_i((value_i - mean)^2) / n, the average squared distance from the mean
            return SumOfSquares(values, nameof(values)) / values.Length;
        }

        /// <summary>
        /// The variance of a population, estimated from a sample of $n$ values, $\sum_i (x_i - \bar{x})^2 / (n - 1)$,
        /// such as the heights of 20 people from a city. Needs at least two values.
        /// </summary>
        public double SampleVariance()
        {
            if (values.Length < 2) throw new ArgumentException("At least two values are required", nameof(values));

            // variance = sum_i((value_i - mean)^2) / (n - 1)
            // Bessel's correction: the values sit closer to their own mean than to the population mean
            // so for independent values, dividing by n gives only variance * (n - 1) / n on average
            return SumOfSquares(values, nameof(values)) / (values.Length - 1);
        }

        /// <summary>
        /// The standard deviation (stddev) of a whole population: the square root of
        /// <see cref="PopulationVariance"/>, in the units of the values.
        /// </summary>
        public double PopulationStandardDeviation() => Math.Sqrt(values.PopulationVariance());

        /// <summary>
        /// The standard deviation (stddev) of a population, estimated from a sample of it: the square root of
        /// <see cref="SampleVariance"/>, in the units of the values.
        /// </summary>
        public double SampleStandardDeviation() => Math.Sqrt(values.SampleVariance());
    }

    extension<T>(ReadOnlySpan<T> x) where T : INumber<T>
    {
        /// <summary>
        /// The sample covariance $\sum_i (x_i - \bar{x})(y_i - \bar{y}) / (n - 1)$ of the pairs $(x_i, y_i)$, in the
        /// units of $x$ times those of $y$.
        /// </summary>
        public double SampleCovariance<TY>(ReadOnlySpan<TY> y) where TY : INumber<TY>
        {
            if (x.Length != y.Length)
                throw new ArgumentException($"x has {x.Length} values, but y has {y.Length}", nameof(y));
            if (x.Length < 2) throw new ArgumentException("At least two values are required", nameof(x));

            // covariance = sum_i((x_i - mean_x) * (y_i - mean_y)) / (n - 1), with n - 1 as in SampleVariance
            // a pair adds to the sum when x and y are on the same side of their means, and takes away on opposite sides
            // so it is positive if they tend to rise together, and negative if one falls as the other rises
            var (originX, originY) = (FirstOrZero(x), FirstOrZero(y));
            var meanX = MeanAbove(originX, x, nameof(x));
            var meanY = MeanAbove(originY, y, nameof(y));
            var (sum, totalX, totalY) = SumProducts(x, y, originX, originY, meanX, meanY);

            // the totals are only 0 if the means did not round, as in SumOfSquares
            sum -= totalX * totalY / x.Length;
            CheckNoOverflow(sum, "x and y");

            return sum / (x.Length - 1);
        }

        /// <summary>
        /// Pearson's correlation coefficient $r$, the covariance over $s_x s_y$, the two standard deviations: how close
        /// the pairs $(x_i, y_i)$ are to a straight line, from -1 (falling) to 1 (rising). A curve can give 0, even
        /// when $x$ decides $y$ exactly.
        /// </summary>
        /// <exception cref="CalculationException">
        /// $x$ or $y$ does not vary: its standard deviation is at most 1e-15 of its mean, or for decimal at most
        /// 1e-27 of its mean or of 1. A long and other large whole numbers do not round, so they only have to differ.
        /// </exception>
        public double Correlation<TY>(ReadOnlySpan<TY> y) where TY : INumber<TY>
        {
            var covariance = x.SampleCovariance(y);
            var deviationX = Math.Sqrt(SumOfSquares(x, nameof(x)) / (x.Length - 1));
            var deviationY = Math.Sqrt(SumOfSquares(y, nameof(y)) / (y.Length - 1));

            // a constant gives 0 / 0, and cannot show whether there is a relationship
            if (IsOnlyRounding<T>(deviationX, x.Mean()))
                throw new CalculationException("x does not vary enough to have a correlation");
            if (IsOnlyRounding<TY>(deviationY, y.Mean()))
                throw new CalculationException("y does not vary enough to have a correlation");

            // correlation = covariance / (deviation_x * deviation_y), where the units cancel
            // on a line y = a + b * x, covariance = b * deviation_x^2 and deviation_y = |b| * deviation_x
            // that leaves b / |b|, which is 1 or -1 however steep the line is
            var correlation = covariance / deviationX / deviationY;

            // rounding can give 1.0000000000000002
            return Math.Clamp(correlation, -1, 1);
        }

        /// <summary>
        /// Spearman's rank correlation coefficient: 1 if $y$ always rises with $x$, along a line or any curve, and -1
        /// if it always falls. It uses only the order of the values, so one wild value moves it little.
        /// </summary>
        /// <remarks>
        /// Only values that are exactly equal are ties. If rounding can separate yours, as it does <c>0.1 + 0.2</c> and
        /// 0.3, round them to fewer digits first.
        /// </remarks>
        /// <exception cref="CalculationException">$x$ or $y$ does not vary.</exception>
        public double SpearmanCorrelation<TY>(ReadOnlySpan<TY> y) where TY : INumber<TY>
        {
            // a curve that always rises becomes a straight line once each value is replaced by its rank
            // textbooks often give 1 - 6 * sum_i(d_i^2) / (n * (n^2 - 1)), where d_i is the difference between the two
            // ranks of a pair. That is the same number, but only if there are no ties
            return Ranks(x, nameof(x)).Correlation(Ranks(y, nameof(y)));
        }

        /// <summary>
        /// Kendall's rank correlation coefficient, tau-b: the share of all pairs of points where $y$ rises with $x$,
        /// minus the share where it falls. Like Spearman's it uses only the order of the values.
        /// </summary>
        /// <remarks>
        /// Without ties, 0.4 means that 70% of the pairs rise and 30% fall. With ties it divides by $\sqrt{n_x n_y}$
        /// instead of all pairs, where $n_x$ pairs differ in $x$ and $n_y$ in $y$. Only values that are exactly equal
        /// are ties, so round yours if a calculation made them. It is usually nearer to 0 than Spearman's. For a
        /// p-value, use <see cref="HypothesisTest.Kendall"/>.
        /// </remarks>
        /// <exception cref="CalculationException">$x$ or $y$ does not vary.</exception>
        public double KendallCorrelation<TY>(ReadOnlySpan<TY> y) where TY : INumber<TY> =>
            ConcordantPairs.Count(x, y).Tau;
    }

    internal static void CheckNoOverflow(double result, string name)
    {
        if (!double.IsFinite(result)) throw new CalculationException($"The spread of {name} is too large for a double");
    }

    /// <summary>The place of each value in the sorted order, from 1. Ties share the average of their places.</summary>
    internal static double[] Ranks<T>(ReadOnlySpan<T> values, string name) where T : INumber<T>
    {
        CheckValues(values, name);

        var sorted = values.ToArray();
        var positions = Enumerable.Range(0, sorted.Length).ToArray();
        Array.Sort(sorted, positions);

        // 10, 20, 20, 30 are in places 1 to 4, and their ranks are 1, 2.5, 2.5, 4
        var ranks = new double[sorted.Length];
        var first = 0;
        while (first < sorted.Length)
        {
            var last = first;
            while (last + 1 < sorted.Length && sorted[last + 1] == sorted[first]) last++;

            // the places count from 1, and the positions from 0
            for (var i = first; i <= last; i++) ranks[positions[i]] = 1 + (first + last) / 2.0;

            first = last + 1;
        }

        return ranks;
    }

    /// <summary>How far a value is above the origin, as a double.</summary>
    private static double Distance<T>(T value, T origin) where T : INumber<T>
    {
        // the origin is 0 for these
        if (FitsInDouble<T>()) return double.CreateChecked(value);

        // 639000000000000100 and 639000000000000200 are the same double, or 128 apart. A long and a decimal have more
        // digits than a double, so subtract first, and 100 is exact
        // with different signs that could overflow, and no digits cancel anyway
        if (T.IsNegative(value) != T.IsNegative(origin))
            return double.CreateChecked(value) - double.CreateChecked(origin);

        // the smaller from the larger, because a ulong has no numbers below 0
        return value >= origin ? double.CreateChecked(value - origin) : -double.CreateChecked(origin - value);
    }

    /// <summary>
    /// Where to measure the distances from: the first value. For a double it is 0, because a double minus another can
    /// round, and 0 leaves it as it is.
    /// </summary>
    private static T FirstOrZero<T>(ReadOnlySpan<T> values) where T : INumber<T> =>
        FitsInDouble<T>() || values.IsEmpty ? T.Zero : values[0];

    /// <summary>Whether a double holds every value of T, for the usual types. The others take the longer way.</summary>
    private static bool FitsInDouble<T>() where T : INumber<T>
    {
        // the compiler works this out for each T, and leaves the other branch out
        return typeof(T) == typeof(double) || typeof(T) == typeof(float)
            || typeof(T) == typeof(Half) || typeof(T) == typeof(int) || typeof(T) == typeof(NFloat);
    }

    /// <summary>Rounding.IsOnlyRounding for any kind of number.</summary>
    private static bool IsOnlyRounding<T>(double deviation, double mean) where T : INumber<T>
    {
        if (FitsInDouble<T>()) return Rounding.IsOnlyRounding(deviation, mean);

        // a decimal has 28 digits, and at most 28 of them after the point. Whole numbers do not round
        return deviation <= (T.Zero is decimal ? 1e-27 * Math.Max(1, Math.Abs(mean)) : 0);
    }

    private static double Mean<T>(ReadOnlySpan<T> values, string name) where T : INumber<T> =>
        MeanAbove(T.Zero, values, name);

    /// <summary>How far the mean of the values is above the origin.</summary>
    private static double MeanAbove<T>(T origin, ReadOnlySpan<T> values, string name) where T : INumber<T>
    {
        CheckValues(values, name);

        // mean = sum_i(value_i) / n, but the total of many timestamps is huge and rounds
        // so start from the first value, and add the average distance to the values
        // when the first is far from the rest, as in 1e6, 0.1, 0.1, ..., those distances are large and round too
        // distances from the true mean average to 0, so any average that is left is an error, and is added back
        var first = Distance(values[0], origin);
        var estimate = first + SumDistances(values, origin, first).Total / values.Length;
        var mean = estimate + SumDistances(values, origin, estimate).Total / values.Length;
        CheckNoOverflow(mean, name);

        return mean;
    }

    private static double SumOfSquares<T>(ReadOnlySpan<T> values, string name) where T : INumber<T>
    {
        // distances from the mean always add up to 0, as those above cancel those below. Squares cannot cancel
        var origin = FirstOrZero(values);
        var (total, sum) = SumDistances(values, origin, MeanAbove(origin, values, name));

        // a mean that rounded by e adds n * e^2 to the sum, and makes the distances add up to n * e and not 0
        // the mean of 1e16 and 1e16 + 2 rounds to 1e16. The distances are 0 and 2, and 0 + 4 - 2^2 / 2 = 2 is right
        sum -= total * total / values.Length;
        CheckNoOverflow(sum, name);

        return sum;
    }

    /// <summary>The sum of the distances from origin + from to the values, and the sum of their squares.</summary>
    private static (double Total, double Squares) SumDistances<T>(ReadOnlySpan<T> values, T origin, double from)
        where T : INumber<T>
    {
        // every addition rounds, and one after another, the first of a million values goes through a million of them
        // so add up each half on its own, and then the two sums (pairwise summation). That leaves about 75
        // halves of much less than 64 values gain little more
        if (values.Length > 64)
        {
            var half = values.Length / 2;
            var left = SumDistances(values[..half], origin, from);
            var right = SumDistances(values[half..], origin, from);

            return (left.Total + right.Total, left.Squares + right.Squares);
        }

        var (total, squares) = (0.0, 0.0);
        foreach (var value in values)
        {
            var distance = Distance(value, origin) - from;
            total += distance;
            squares += distance * distance;
        }

        return (total, squares);
    }

    /// <summary>The sum of distance_x * distance_y over the pairs, and the sums of both distances.</summary>
    private static (double Products, double TotalX, double TotalY) SumProducts<TX, TY>(
        ReadOnlySpan<TX> x, ReadOnlySpan<TY> y, TX originX, TY originY, double fromX, double fromY)
        where TX : INumber<TX>
        where TY : INumber<TY>
    {
        // in halves, as in SumDistances
        if (x.Length > 64)
        {
            var half = x.Length / 2;
            var left = SumProducts(x[..half], y[..half], originX, originY, fromX, fromY);
            var right = SumProducts(x[half..], y[half..], originX, originY, fromX, fromY);

            return (left.Products + right.Products, left.TotalX + right.TotalX, left.TotalY + right.TotalY);
        }

        var (products, totalX, totalY) = (0.0, 0.0, 0.0);
        for (var i = 0; i < x.Length; i++)
        {
            var distanceX = Distance(x[i], originX) - fromX;
            var distanceY = Distance(y[i], originY) - fromY;
            products += distanceX * distanceY;
            totalX += distanceX;
            totalY += distanceY;
        }

        return (products, totalX, totalY);
    }
}
