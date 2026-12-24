using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Signals;

/// <summary>
/// How alike a signal $x$ and a reference $y$ are when one is moved along the other, to find the delay between them. At
/// a lag of $l$ it is $\sum_t x_{t+l}\,y_t$, once both have a mean of 0 and a norm of 1. Of a signal with itself it
/// is the autocorrelation, which has a peak at each period.
/// </summary>
/// <remarks>
/// A lag leaves fewer samples that overlap, and so a smaller value. This pulls a delay towards 0, by a lot for a smooth
/// pulse that is wide beside the recording, so record for much longer than the pulse and the longest delay. A trend in
/// both hides the delay, so subtract it first. If both repeat, a delay of whole periods more or less fits about as
/// well.
/// </remarks>
public sealed class CrossCorrelation
{
    private CrossCorrelation(int[] lags, double[] values)
    {
        Lags = lags;
        Values = values;

        // work it out now, because the caller may change Lags and Values
        Delay = lags[Array.IndexOf(values, values.Max())];
    }

    /// <summary>How many samples later in the signal than in the reference, and negative for earlier.</summary>
    public int[] Lags { get; }

    /// <summary>
    /// <c>Values[i]</c> belongs to <c>Lags[i]</c>, and is from -1 to 1. At lag 0, two lists of the same length have
    /// their <see cref="SampleStatistics"/> Correlation.
    /// </summary>
    public double[] Values { get; }

    /// <summary>
    /// The lag with the largest value, where <c>signal[t]</c> is most like <c>reference[t - Delay]</c>. Divide it by
    /// the sample rate for a time. For a copy that is upside down, look for the lowest value instead.
    /// </summary>
    public int Delay { get; }

    /// <summary>Compares the signal with the reference at every lag where they overlap.</summary>
    /// <param name="signal">Such as what a microphone heard. The lengths can differ.</param>
    /// <param name="reference">Such as the sound that was played, at the same sample rate.</param>
    /// <exception cref="CalculationException">
    /// The standard deviation of one of them is at most $10^{-15}$ of its mean, as where all its values are equal.
    /// </exception>
    public static CrossCorrelation Between(ReadOnlySpan<double> signal, ReadOnlySpan<double> reference)
    {
        // value(lag) = sum_t(signal[t + lag] * reference[t]), once both have a mean of 0 and are unit vectors
        // the inner product of two unit vectors is from -1 to 1 (Cauchy-Schwarz)
        var x = Normalize(signal, nameof(signal));
        var y = Normalize(reference, nameof(reference));

        // a convolution has indices that add up to a constant, and these have a constant difference
        // so turn the reference round: entry t moves to y.Length - 1 - t, and entry k has lag k - (y.Length - 1)
        Array.Reverse(y);
        var values = Convolution.ByFourierTransform(x, y);
        for (var k = 0; k < values.Length; k++)
        {
            // rounding can give 1.0000000000000002
            values[k] = Math.Clamp(values[k], -1, 1);
        }

        return new CrossCorrelation([.. Enumerable.Range(1 - y.Length, values.Length)], values);
    }

    private static double[] Normalize(ReadOnlySpan<double> values, string name)
    {
        CheckValues(values, name);

        var mean = values.Mean();
        var deviation = values.PopulationStandardDeviation();
        if (Rounding.IsOnlyRounding(deviation, mean))
            throw new CalculationException($"{name} does not vary enough to have a correlation");

        // the squared distances from the mean add up to n * deviation^2
        var length = deviation * Math.Sqrt(values.Length);
        var normalized = new double[values.Length];
        for (var i = 0; i < normalized.Length; i++)
        {
            normalized[i] = (values[i] - mean) / length;
        }

        return normalized;
    }
}
