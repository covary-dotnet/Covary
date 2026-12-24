using Covary.Numerics.Calculus;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// An error that is equally likely in both directions, with a size that is an <see cref="Exponential"/>. Its density is
/// $e^{-|x - \mu| / s} / (2s)$, for a mean $\mu$ and a scale $s$. Its peak is sharper and its tails are heavier than
/// those of a <see cref="Normal"/>. It is also called the double exponential.
/// </summary>
/// <remarks>
/// The scale $s$ is the average distance from the mean. The standard deviation is $\sqrt{2} \approx 1.41$ times as
/// large. For probabilities, about 12 digits are right.
/// </remarks>
public sealed record Laplace : IContinuousDistribution
{
    /// <param name="mean">The mean, which is also the median and the peak. Often called the location.</param>
    /// <param name="scale">The average distance from the mean. Must be above 0.</param>
    public Laplace(double mean, double scale)
    {
        CheckFinite(mean, nameof(mean));
        CheckPositive(scale, nameof(scale));

        Mean = mean;
        Scale = scale;
    }

    /// <summary>
    /// Fits by maximum likelihood: no other Laplace makes the values more likely. Its mean is the median of the values,
    /// so a few that are far out hardly move it.
    /// </summary>
    /// <param name="values">Independent values, at least two that differ.</param>
    /// <exception cref="CalculationException">
    /// The values do not vary by more than rounding, about $10^{-15}$ of their size.
    /// </exception>
    public static Laplace Fit(ReadOnlySpan<double> values)
    {
        // the log of the product of the densities is -n * log(2 * scale) - sum_i(|x_i - mean|) / scale
        // a mean that moves up gets further from each value below it, and as much closer to each one above it
        // so the sum is smallest with as many values above as below, at the median
        // the derivative with respect to the scale is then 0 at the average distance from the median
        var median = values.Median();
        var sum = 0.0;
        foreach (var value in values) sum += Math.Abs(value - median);
        var scale = sum / values.Length;

        if (Rounding.IsOnlyRounding(scale, median))
            throw new CalculationException("values do not vary enough to fit a Laplace distribution");

        return new Laplace(median, scale);
    }

    public double Mean { get; }

    /// <summary>The scale $s$, the average distance from the mean.</summary>
    public double Scale { get; }

    /// <summary>The variance, $2s^2$.</summary>
    // the average of the squared distance, which for an Exponential is its variance + its mean^2 = scale^2 + scale^2
    public double Variance => 2 * Scale * Scale;

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        // density = exp(-|x - mean| / scale) / (2 * scale), half of an Exponential on each side
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    public double LogDensity(double x) => -Math.Abs(x - Mean) / Scale - Math.Log(2 * Scale);

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // 1 / scale towards the mean from either side, however far away, and 0 at the peak itself
        return WithSlope(x, LogDensity(x.Value), x.Value.CompareTo(Mean) / -Scale);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => AreaBelow((x - Mean) / Scale);

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        // the curve is the same on both sides of the mean. 1 - CumulativeProbability(x) would lose a small answer
        return AreaBelow((Mean - x) / Scale);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a mean of 0 and
    /// a scale of 1, <c>Quantile(0.975)</c> is 3.00, where a normal with the same standard deviation has 2.77.
    /// </summary>
    /// <param name="probability">Above 0 and below 1, because there is no smallest or largest value.</param>
    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // probability = exp(z) / 2 below the mean, so z = log(2 * probability), and above it the mirror image
        return probability < 0.5
            ? Mean + Scale * Math.Log(2 * probability)
            : Mean - Scale * Math.Log(2 * (1 - probability));
    }

    public double Sample(Random random)
    {
        // the size of the error, by inverse transform sampling as in Exponential, and then its sign
        // NextDouble can return 0 but never 1, so 1 - NextDouble() keeps log(0) out
        var error = -Scale * Math.Log(1 - random.NextDouble());

        return random.NextDouble() < 0.5 ? Mean - error : Mean + error;
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The area to the left of z, for a mean of 0 and a scale of 1.</summary>
    private static double AreaBelow(double z) => z < 0 ? Math.Exp(z) / 2 : 1 - Math.Exp(-z) / 2;
}
