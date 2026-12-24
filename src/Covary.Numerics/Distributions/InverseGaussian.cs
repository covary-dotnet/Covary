using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The time $x$ until a random walk with a drift first reaches a line, such as the time until a battery is flat. With a
/// mean $\mu$ and a shape $\lambda$, its density is proportional to
/// $x^{-3/2} \exp(-\lambda (x - \mu)^2 / (2 \mu^2 x))$. Also called the Wald distribution. It is not the inverse of a
/// <see cref="Normal"/>.
/// </summary>
/// <remarks>
/// For a line at a distance $d$, a drift $v$ towards it and a variance of $s^2$ per unit of time, $\mu = d / v$ and
/// $\lambda = d^2 / s^2$. SciPy's invgauss takes $\mu / \lambda$, with $\lambda$ as its scale.
/// <para>
/// For probabilities, about 12 digits are right. A shape far below the mean gives a heavy tail, which loses some of
/// them: for $\lambda = \mu / 10{,}000$, 9 are left at its far end, and for $\lambda = \mu / 10^8$ only 5.
/// </para>
/// </remarks>
public sealed record InverseGaussian : IContinuousDistribution
{
    /// <param name="mean">Above 0.</param>
    /// <param name="shape">Above 0, in the units of the mean. A larger one keeps the values closer to it.</param>
    public InverseGaussian(double mean, double shape)
    {
        CheckPositive(mean, nameof(mean));
        CheckPositive(shape, nameof(shape));

        Mean = mean;
        Shape = shape;
    }

    /// <summary>Fits by maximum likelihood: no other mean and shape make the values more likely.</summary>
    /// <param name="values">
    /// Independent times above 0, at least two that differ. If you leave out walks that are still under way, the
    /// others are too short on average.
    /// </param>
    /// <remarks>
    /// Few values give a shape that is too large: typically twice the true one for 3 values, and 1.2 times for 10.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary by more than rounding, about $10^{-15}$ of their size.
    /// </exception>
    public static InverseGaussian Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        CheckPositive(values, nameof(values));

        // add up the logs of the densities. The derivatives are 0 where the mean is the average, and 1 / shape is the
        // average of (x - mean)^2 / (mean^2 * x). Here it is multiplied by the mean, so that it has no units
        var mean = values.Mean();
        var spread = 0.0;
        foreach (var value in values) spread += (value - mean) / mean * ((value - mean) / value) / values.Length;

        if (Rounding.IsOnlyRounding(Math.Sqrt(spread), 1))
            throw new CalculationException("values do not vary enough to fit an inverse Gaussian distribution");

        return new InverseGaussian(mean, mean / spread);
    }

    public double Mean { get; }

    /// <summary>The shape $\lambda$. The larger it is, the closer the values are to the mean.</summary>
    public double Shape { get; }

    /// <summary>The variance, $\mu^3 / \lambda$.</summary>
    // each unit of distance takes a time of its own, independent of the others, so the variance grows with the distance
    // as the mean does. It is d * s^2 / v^3 = mean^3 / shape
    public double Variance => Mean * Mean * (Mean / Shape);

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        // density = root(shape / (2 * pi * x^3)) * exp(-z^2 / 2), with the z of PastLine
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity up to 0.</summary>
    public double LogDensity(double x)
    {
        if (x <= 0 || double.IsPositiveInfinity(x)) return double.NegativeInfinity;

        var z = PastLine(x);
        return 0.5 * (Math.Log(Shape) - Math.Log(2 * Math.PI) - 3 * Math.Log(x) - z * z);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= 0) return 0;
        if (x > Mean) return 1 - ProbabilityAbove(x);

        // a walk is past the line at time x with probability P(Z > -z), for a standard normal Z. Others have crossed it
        // and come back, and are added
        return SmallerSide(x, sign: 1);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= Mean) return 1 - CumulativeProbability(x);
        if (double.IsPositiveInfinity(x)) return 0;

        // P(Z > z), less those that have crossed the line and come back
        return SmallerSide(x, sign: -1);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a mean of 1 and
    /// a shape of 1, <c>Quantile(0.5)</c> is 0.68: half of the walks arrive well before the mean.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        // the smaller side keeps its digits
        double DensityTimesX(double x) => Math.Exp(LogDensity(x) + Math.Log(x));
        return probability <= 0.5
            ? Quantiles.Find(probability, Mean, CumulativeProbability, DensityTimesX)
            : Quantiles.FindFromAbove(1 - probability, Mean, ProbabilityAbove, DensityTimesX);
    }

    public double Sample(Random random)
    {
        // by Michael, Schucany and Haas (1976): z^2 = shape * (x - mean)^2 / (mean^2 * x) is the square of a standard
        // normal. Draw that, and solve for x. There are two answers, whose product is mean^2
        // the smaller one is right with probability mean / (mean + smaller)
        var z = Normal.Standard.Sample(random);
        var w = z * z * Mean / Shape / 2;
        var smaller = Mean / (1 + w + Math.Sqrt(w * (w + 2)));

        return random.NextDouble() * (Mean + smaller) < Mean ? smaller : Mean * (Mean / smaller);
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>P(Z > |z|), plus or minus the probability to have crossed the line by time x and come back.</summary>
    private double SmallerSide(double x, int sign)
    {
        var z = PastLine(x);
        var height = Normal.Standard.Density(z);
        if (height == 0) return 0;

        // without a drift, a walk that has crossed is as likely to end below the line as above it (the reflection
        // principle). A drift multiplies this by exp(2 * v * d / s^2) = exp(2 * shape / mean), so the second
        // probability is exp(2 * shape / mean) * P(Z > y), with y as z, but for a line at -d
        // the first factor can overflow, but 2 * shape / mean is (y^2 - z^2) / 2, so it turns the density at y into
        // that at z, and leaves the ratio
        var y = Math.Sqrt(Shape / x) * ((x + Mean) / Mean);
        return height * (Normal.AreaAboveOverDensity(Math.Abs(z)) + sign * Normal.AreaAboveOverDensity(y));
    }

    /// <summary>
    /// z, how far the average walk is past the line at time x, in standard deviations: (v * x - d) / (s * root(x)).
    /// </summary>
    private double PastLine(double x) => Math.Sqrt(Shape / x) * ((x - Mean) / Mean);
}
