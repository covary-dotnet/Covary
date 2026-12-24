using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A value above a high threshold $u$, such as an insurance loss of more than a million:
/// $P(X > x) = (1 + \xi z)^{-1/\xi}$, where $z = (x - u) / \sigma$ for a scale $\sigma$. A shape $\xi$ of 0 is an
/// <see cref="Exponential"/> from the threshold on, and one above 0 has a heavier tail, as in R and SciPy's genpareto.
/// </summary>
/// <remarks>
/// To compare: with a threshold of 0 and a scale of 1, <c>Quantile(0.99)</c> is 18 for a shape of 0.5, and 1.8 for
/// -0.5. A shape below 0 has a highest value, $u - \sigma / \xi$. With a shape above 0 and $u = \sigma / \xi$ it is a
/// <see cref="Pareto"/> with a shape of $1 / \xi$.
/// <para>
/// For probabilities, about 12 digits are right. Next to an upper end, rounding $x$ costs some of them.
/// </para>
/// </remarks>
public sealed record GeneralizedPareto : IContinuousDistribution
{
    /// <param name="threshold">The smallest value.</param>
    /// <param name="scale">Above 0.</param>
    /// <param name="shape">Usually between -0.5 and 1. Often called $\xi$.</param>
    public GeneralizedPareto(double threshold, double scale, double shape)
    {
        CheckFinite(threshold, nameof(threshold));
        CheckPositive(scale, nameof(scale));
        CheckFinite(shape, nameof(shape));

        Threshold = threshold;
        Scale = scale;
        Shape = shape;
    }

    /// <summary>
    /// Fits by maximum likelihood: no other scale and shape near them make the values more likely, for a shape above
    /// -1.
    /// </summary>
    /// <param name="values">
    /// Independent values of at least the threshold. Leave out the others, as in <c>losses.Where(x => x >= 1000)</c>.
    /// </param>
    /// <param name="threshold">
    /// High enough that only the tail is above it, and low enough to leave 50 values or more.
    /// </param>
    /// <exception cref="CalculationException">
    /// The values do not vary from the threshold by more than rounding, about $10^{-15}$ of it, or have no most likely
    /// shape between -1 and 10. The second happens to about 1 in 4 samples of 10 values.
    /// </exception>
    public static GeneralizedPareto Fit(ReadOnlySpan<double> values, double threshold)
    {
        CheckValues(values, nameof(values));
        CheckFinite(threshold, nameof(threshold));

        var range = 0.0;
        for (var i = 0; i < values.Length; i++)
        {
            if (values[i] < threshold)
                throw new ArgumentException(
                    $"values[{i}] is {values[i]}, but must be at least {threshold}", nameof(values));

            range = Math.Max(range, values[i] - threshold);
        }

        if (Rounding.IsOnlyRounding(range, threshold))
            throw new CalculationException($"values are all {threshold}, or so close to it that no scale fits");

        var shares = new double[values.Length];
        for (var i = 0; i < shares.Length; i++) shares[i] = (values[i] - threshold) / range;

        var best = TailShape.MostLikely(shares, FitWith, fit => fit.Shape);
        return new GeneralizedPareto(threshold, range * best.Scale, best.Shape);

        GeneralizedPareto FitWith(double bend)
        {
            // without the bend, the values have an exponential distribution, and the mean is the most likely scale
            // with v = scale * y, exp(bend * v) is exp(bend * scale * y), so the shape is bend * scale
            var scale = shares.Average(share => TailShape.Straighten(share, bend));

            return new GeneralizedPareto(threshold: 0, scale, bend * scale);
        }
    }

    /// <summary>The threshold $u$, the lowest value there is.</summary>
    public double Threshold { get; }

    /// <summary>The scale $\sigma$, which says how far the values spread.</summary>
    public double Scale { get; }

    /// <summary>The shape $\xi$. Above 0 the tail is heavy, and below 0 there is a highest value.</summary>
    public double Shape { get; }

    /// <summary>
    /// The mean, $u + \sigma / (1 - \xi)$. Infinite from $\xi = 1$ on, where a few huge values keep pulling the average
    /// up.
    /// </summary>
    // the area under ProbabilityAbove(x) from the threshold on, which is where the integral of a power is easy
    public double Mean => Shape < 1 ? Threshold + Scale / (1 - Shape) : double.PositiveInfinity;

    /// <summary>
    /// The variance, $\sigma^2 / ((1 - \xi)^2 (1 - 2\xi))$. Infinite from $\xi = 1 / 2$ on, or NaN from 1 on, where
    /// there is no finite mean.
    /// </summary>
    public double Variance => Shape switch
    {
        < 0.5 => Scale / (1 - Shape) * (Scale / (1 - Shape)) / (1 - 2 * Shape),
        < 1 => double.PositiveInfinity,
        _ => double.NaN
    };

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at the upper
    /// end for a shape below -1.
    /// </summary>
    public double Density(double x)
    {
        // density = (1 + shape * z)^(-1 / shape - 1) / scale, where z = (x - threshold) / scale
        return Math.Exp(LogDensity(x));
    }

    /// <summary>
    /// The log of the density, even where the density rounds to 0. It is minus infinity outside the range.
    /// </summary>
    public double LogDensity(double x)
    {
        if (double.IsNaN(x)) return double.NaN;

        var z = (x - Threshold) / Scale;
        if (z < 0 || Shape * z < -1) return double.NegativeInfinity;

        // y is infinite at the upper end. With a shape of -1, the density is the same everywhere
        var logPower = Shape == -1 ? 0 : -(1 + Shape) * TailShape.Straighten(z, Shape);

        return logPower - Math.Log(Scale);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => x <= Threshold ? 0 : -ExpMinusOne(-Straight(x));

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        // (1 + shape * z)^(-1 / shape), as exp(-y). That is the tail of an exponential, and the shape bends y
        return x <= Threshold ? 1 : Math.Exp(-Straight(x));
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. If 5% of the losses
    /// are above the threshold, 1 in 1,000 of all losses is above <c>Quantile(0.98)</c>, because 2% of 5% is 0.1%.
    /// </summary>
    /// <param name="probability">
    /// At least 0 and below 1. It can be 1 for a shape below 0, which has a largest value.
    /// </param>
    public double Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));
        if (probability == 1 && Shape >= 0)
            throw new ArgumentOutOfRangeException(
                nameof(probability), probability, $"With a shape of {Shape}, there is no largest value");

        return Threshold + Scale * TailShape.Bend(-LogOnePlus(-probability), Shape);
    }

    public double Sample(Random random) => Quantile(random.NextDouble());

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>y, which has an exponential distribution with a rate of 1.</summary>
    private double Straight(double x) => TailShape.Straighten((x - Threshold) / Scale, Shape);
}
