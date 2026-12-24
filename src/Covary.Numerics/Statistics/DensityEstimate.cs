using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// A smooth curve in place of a histogram: it estimates the probability density of the population that $n$ values $x_i$
/// were drawn from. This is a kernel density estimate (KDE), $\frac{1}{nh} \sum_i \varphi((x - x_i) / h)$, where
/// $\varphi$ is the standard normal density and $h$ the bandwidth.
/// </summary>
/// <remarks>
/// If the population stops at a limit, as waiting times do at 0, the curve still goes past it, and is too low just
/// inside. If most values are equal apart from rounding, round them first or pass a bandwidth.
/// </remarks>
public sealed class DensityEstimate
{
    private readonly double[] _values;

    private DensityEstimate(double[] values, double bandwidth)
    {
        _values = values;
        Bandwidth = bandwidth;
    }

    /// <summary>The standard deviation of the bump around each value, in the units of the values.</summary>
    public double Bandwidth { get; }

    /// <summary>Estimates the density from a copy of the values.</summary>
    /// <param name="values">Independent values, at least two if there is no bandwidth.</param>
    /// <param name="bandwidth">
    /// A larger one gives a smoother curve. The default is Silverman's rule of thumb, which suits a population with one
    /// peak. If there are several, it makes them too wide and too low, so try a smaller one.
    /// </param>
    /// <exception cref="CalculationException">
    /// There is no bandwidth, and the values do not vary: their standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static DensityEstimate Fit(ReadOnlySpan<double> values, double? bandwidth = null)
    {
        CheckValues(values, nameof(values));
        if (bandwidth is { } given) CheckPositive(given, nameof(bandwidth));

        return new DensityEstimate(values.ToArray(), bandwidth ?? SilvermanBandwidth(values));
    }

    /// <summary>
    /// The estimated probability density: probability per unit of $x$, so it can be above 1. To plot it, go from 3
    /// bandwidths below the smallest value to 3 above the largest. The time grows with the number of values.
    /// </summary>
    public double Density(double x)
    {
        // a value is evidence for others near it, so replace each of the n values by a bump with an area of 1 / n
        // the bump is a normal density with the value as its mean and the bandwidth as its standard deviation
        // density = sum_i(standard_normal((x - value_i) / bandwidth)) / (n * bandwidth)
        var sum = 0.0;
        foreach (var value in _values)
        {
            sum += Normal.Standard.Density((x - value) / Bandwidth);
        }

        return sum / _values.Length / Bandwidth;
    }

    private static double SilvermanBandwidth(ReadOnlySpan<double> values)
    {
        var deviation = values.SampleStandardDeviation();
        if (Rounding.IsOnlyRounding(deviation, values.Mean()))
            throw new CalculationException("The values do not vary enough to choose a bandwidth. Pass one to Fit");

        // a few wild values can make the deviation huge, and hardly move the quartiles
        // the quartiles of a normal are 1.34 deviations apart, so the distance between them / 1.34 is a second estimate
        // of the deviation. Take the smaller one
        // if the middle half of the values are equal, so are the quartiles, and only the deviation is left
        var lowerQuartile = values.Quantile(0.25);
        var upperQuartile = values.Quantile(0.75);
        var betweenQuartiles = upperQuartile - lowerQuartile;
        var spread = Rounding.IsOnlyRounding(betweenQuartiles, upperQuartile)
            ? deviation
            : Math.Min(deviation, betweenQuartiles / 1.34);

        // wide bumps flatten the peaks, and narrow ones follow the chance gaps between values. More values leave
        // smaller gaps, and for a normal population the total error is smallest at 1.06 * deviation * n^(-1/5)
        // Silverman (1986) takes 0.9, which costs a normal little and does better with skew or two peaks
        return 0.9 * spread * Math.Pow(values.Length, -0.2);
    }
}
