using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// The mean and the variance of values that come one at a time, or that are too many to keep in memory. It keeps none
/// of them.
/// </summary>
/// <remarks>
/// For values in an array, use <see cref="SampleStatistics"/>. Do not add to one object from several threads. Give each
/// thread its own, and add them together at the end.
/// <para>
/// A long above $2^{53}$, such as <c>DateTime.Ticks</c>, is rounded when it becomes a double. Subtract the first
/// one from each before you add them.
/// </para>
/// </remarks>
public sealed class RunningStatistics
{
    private double _mean;
    private double _sumOfSquares;

    // what rounding took from _mean in the last step, so _mean + _lost is closer to the true mean
    private double _lost;

    /// <summary>How many values have been added.</summary>
    public long Count { get; private set; }

    /// <summary>The mean of the values so far.</summary>
    /// <exception cref="InvalidOperationException">No values have been added.</exception>
    public double Mean
    {
        get
        {
            if (Count == 0) throw new InvalidOperationException("Add at least one value first");
            SampleStatistics.CheckNoOverflow(_mean, "the values");

            return _mean;
        }
    }

    /// <summary>Estimates the variance of the population that the values were drawn from.</summary>
    /// <exception cref="InvalidOperationException">Fewer than two values have been added.</exception>
    public double SampleVariance
    {
        get
        {
            if (Count < 2) throw new InvalidOperationException("Add at least two values first");
            SampleStatistics.CheckNoOverflow(_sumOfSquares, "the values");

            return _sumOfSquares / (Count - 1);
        }
    }

    /// <summary>The square root of <see cref="SampleVariance"/>, in the units of the values.</summary>
    public double SampleStandardDeviation => Math.Sqrt(SampleVariance);

    /// <summary>Adds one value.</summary>
    public void Add(double value)
    {
        CheckFinite(value, nameof(value));

        Add(count: 1, value, lost: 0, sumOfSquares: 0);
    }

    /// <summary>Adds every value that another has seen, as if it had come here. The other is not changed.</summary>
    public void Add(RunningStatistics other)
    {
        ArgumentNullException.ThrowIfNull(other);

        Add(other.Count, other._mean, other._lost, other._sumOfSquares);
    }

    private void Add(long count, double mean, double lost, double sumOfSquares)
    {
        if (Count == 0)
        {
            (Count, _mean, _lost, _sumOfSquares) = (count, mean, lost, sumOfSquares);
            return;
        }

        // two groups of n1 and n2 values, with d = mean2 - mean1, have together
        // mean = mean1 + d * n2 / (n1 + n2)
        // sum_of_squares = sum_of_squares1 + sum_of_squares2 + d^2 * n1 * n2 / (n1 + n2)
        // a single value is a group with n2 = 1 and no spread, and then this is Welford's method
        // the average of the squares minus the square of the mean is shorter, but near 1e9 it loses a variance of 1
        var distance = mean - _mean + (lost - _lost);
        var share = count / (double)(Count + count);
        _sumOfSquares += sumOfSquares + distance * distance * Count * share;
        Count += count;

        // after 100 million values near 1e9, a step of 1 / n is too small to change the mean, and would be lost
        // so carry what each step loses over to the next one (compensated summation)
        var step = _lost + distance * share;
        var next = _mean + step;
        _lost = step - (next - _mean);
        _mean = next;
    }
}
