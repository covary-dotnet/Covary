using Covary.Numerics.Calculus;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A bell with tails so heavy that it has no mean. The average of many values is as uncertain as one value, so use the
/// median $m$. With a scale $s$, its density is $1 / (\pi s (1 + z^2))$, where $z = (x - m) / s$.
/// </summary>
/// <remarks>
/// A standard normal divided by another is a Cauchy with $m = 0$ and $s = 1$. For any two independent normals with a
/// mean of 0, $s$ is the ratio of their standard deviations. For probabilities, about 15 digits are right.
/// </remarks>
public sealed record Cauchy : IContinuousDistribution
{
    /// <param name="median">The median, which is also the peak. Often called the location.</param>
    /// <param name="scale">Above 0. Half of the values are closer to the median than this.</param>
    public Cauchy(double median, double scale)
    {
        CheckFinite(median, nameof(median));
        CheckPositive(scale, nameof(scale));

        Median = median;
        Scale = scale;
    }

    /// <summary>The median $m$, the middle of the bell.</summary>
    public double Median { get; }

    /// <summary>The scale $s$. Half of the values are within this distance of the median.</summary>
    public double Scale { get; }

    /// <summary>Always NaN, because there is no mean.</summary>
    // far out x * density falls only as 1 / x, and the area under that grows like log(x) without end, on both sides
    // so the average depends on how far each side is counted, and infinity - infinity has no value
    public double Mean => double.NaN;

    /// <summary>Always NaN, because there is no mean to measure from.</summary>
    public double Variance => double.NaN;

    /// <summary>Always NaN, as the variance is.</summary>
    public double StandardDeviation => double.NaN;

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        // density = 1 / (pi * scale * (1 + z^2)), where z = (x - median) / scale
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    public double LogDensity(double x)
    {
        // Hypot(1, z) is root(1 + z^2), and stays finite where z^2 is too large for a double
        return -2 * Math.Log(double.Hypot(1, (x - Median) / Scale)) - Math.Log(Math.PI * Scale);
    }

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // the slope of -log(1 + z^2), where z changes by 1 / scale for each 1 of x
        var z = (x.Value - Median) / Scale;

        return WithSlope(x, LogDensity(x.Value), -2 * z / (1 + z * z) / Scale);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => AreaBelow((x - Median) / Scale);

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        // the curve is the same on both sides of the median. 1 - CumulativeProbability(x) would lose a small answer
        return AreaBelow((Median - x) / Scale);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a median of 0
    /// and a scale of 1, <c>Quantile(0.975)</c> is 12.7, where a standard normal has 1.96.
    /// </summary>
    /// <param name="probability">Above 0 and below 1, because there is no smallest or largest value.</param>
    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // the angle in AreaBelow is pi * probability, and has the tangent 1 / -z
        // TanPi(p) is tan(pi * p) without rounding pi * p, which would lose the digits of a p close to 1
        return Median - Scale / double.TanPi(probability);
    }

    public double Sample(Random random)
    {
        // inverse transform sampling: draw a probability uniformly from the lower half, and then a side
        // NextDouble can return 0 but never 1, so 1 - NextDouble() is never 0
        var below = Quantile((1 - random.NextDouble()) / 2);

        return random.NextDouble() < 0.5 ? below : 2 * Median - below;
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The area to the left of z, for a median of 0 and a scale of 1.</summary>
    private static double AreaBelow(double z)
    {
        // the derivative of atan(z) is 1 / (1 + z^2), so the area is 1/2 + atan(z) / pi
        // far to the left that is a half minus nearly a half. It is also the angle of the point (-z, 1) from the
        // x axis, as a share of pi, which Atan2Pi works out without a subtraction
        return double.Atan2Pi(1, -z);
    }
}
