using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The largest of many values, such as the highest level of a river in a year:
/// $P(X \le x) = \exp(-(1 + \xi z)^{-1/\xi})$, where $z = (x - \mu) / \sigma$ for a location $\mu$ and a scale
/// $\sigma$. A shape $\xi$ of 0 is the Gumbel distribution, and one above 0 has a heavier tail, as in R and most books.
/// SciPy's genextreme takes $-\xi$.
/// </summary>
/// <remarks>
/// To compare: with a location of 0 and a scale of 1, <c>Quantile(0.99)</c> is 17.95 for a shape of 0.5, and 1.80 for
/// -0.5. A shape above 0 (Frechet) has a lowest value, and one below 0 (reversed Weibull) a highest, both at
/// $\mu - \sigma / \xi$. For the smallest of many values, change all the signs.
/// <para>
/// For probabilities, about 12 digits are right, and for the variance about 10. Next to an end of the range, rounding
/// $x$ costs some of them.
/// </para>
/// </remarks>
public sealed record GeneralizedExtremeValue : IContinuousDistribution
{
    /// <param name="location">
    /// The $\mu$ of the formula. For any shape, $1 / e$ of the values, or 37%, are below it.
    /// </param>
    /// <param name="scale">Above 0.</param>
    /// <param name="shape">Usually between -0.5 and 0.5. Often called $\xi$.</param>
    public GeneralizedExtremeValue(double location, double scale, double shape)
    {
        CheckFinite(location, nameof(location));
        CheckPositive(scale, nameof(scale));
        CheckFinite(shape, nameof(shape));

        Location = location;
        Scale = scale;
        Shape = shape;
    }

    /// <summary>
    /// Fits by maximum likelihood: no other settings near them make the values more likely, for a shape above -1.
    /// </summary>
    /// <param name="values">Independent values, each the largest of many, such as one for each year.</param>
    /// <remarks>
    /// With fewer than about 30 values the shape is little more than a guess, and <see cref="FitGumbel"/> often gives a
    /// better 100-year flood. For a shape well above 0, though, that one is too low.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary by more than rounding, about $10^{-15}$ of their size, or have no most likely shape
    /// between -1 and 10. The second happens to about 1 in 10 samples of 10 values.
    /// </exception>
    public static GeneralizedExtremeValue Fit(ReadOnlySpan<double> values)
    {
        var (smallest, range) = CheckedRange(values);
        var shares = new double[values.Length];
        for (var i = 0; i < shares.Length; i++) shares[i] = (values[i] - smallest) / range;

        var best = TailShape.MostLikely(shares, FitWith, fit => fit.Shape);
        return new GeneralizedExtremeValue(smallest + range * best.Location, range * best.Scale, best.Shape);

        GeneralizedExtremeValue FitWith(double bend)
        {
            // with y = (v - location) / scale, exp(bend * v) is exp(bend * location) * exp(bend * scale * y). So the
            // shape is bend * scale, and the first factor stretches the scale
            var straight = FitGumbel([.. shares.Select(share => TailShape.Straighten(share, bend))]);

            return new GeneralizedExtremeValue(
                TailShape.Bend(straight.Location, bend),
                straight.Scale * Math.Exp(bend * straight.Location),
                bend * straight.Scale);
        }
    }

    /// <summary>Fits a Gumbel distribution, with a shape of 0, by maximum likelihood.</summary>
    /// <param name="values">Independent values, each the largest of many. At least two that differ.</param>
    /// <exception cref="CalculationException">
    /// The values do not vary by more than rounding, about $10^{-15}$ of their size.
    /// </exception>
    public static GeneralizedExtremeValue FitGumbel(ReadOnlySpan<double> values)
    {
        // if x has a Gumbel distribution, exp(-x) has a Weibull distribution with a shape of 1 / scale
        var (smallest, _) = CheckedRange(values);
        var logs = new double[values.Length];
        for (var i = 0; i < logs.Length; i++) logs[i] = smallest - values[i];
        var (shape, logScale) = Weibull.FitLogs(logs);

        return new GeneralizedExtremeValue(smallest - logScale, 1 / shape, shape: 0);
    }

    /// <summary>The location $\mu$. About 37% of the values are below it.</summary>
    public double Location { get; }

    /// <summary>The scale $\sigma$, which says how far the values spread.</summary>
    public double Scale { get; }

    /// <summary>The shape $\xi$. Above 0 the upper tail is heavy, and below 0 there is a highest value.</summary>
    public double Shape { get; }

    /// <summary>
    /// The mean, $\mu + \sigma (\Gamma(1 - \xi) - 1) / \xi$, or about $\mu + 0.5772 \sigma$ for $\xi = 0$. Infinite
    /// from $\xi = 1$ on, where a few huge values keep pulling the average up.
    /// </summary>
    public double Mean => Shape < 1 ? Location + Scale * TailShape.Bend(LogMeanPower, Shape) : double.PositiveInfinity;

    /// <summary>
    /// The variance, $\sigma^2 (\Gamma(1 - 2\xi) - \Gamma(1 - \xi)^2) / \xi^2$, or $\pi^2 \sigma^2 / 6$ for $\xi = 0$.
    /// Infinite from $\xi = 1 / 2$ on, or NaN from 1 on, where there is no finite mean.
    /// </summary>
    public double Variance => Shape switch
    {
        // scale^2 * (gamma(1 - 2 * shape) - gamma(1 - shape)^2) / shape^2, which is scale^2 * pi^2 / 6 for a shape of 0
        < 0.5 => Math.Pow(Scale * Math.Exp(Shape * LogMeanPower), 2)
                 * TailShape.Bend(GammaFunction.LogRatioOfMoments(-Shape), Shape * Shape),
        < 1 => double.PositiveInfinity,
        _ => double.NaN
    };

    public double StandardDeviation => Math.Sqrt(Variance);

    // x = location + scale * (t^-shape - 1) / shape, with the t of ExpectedAbove
    // a value is x or less with probability exp(-t). So for a random x, t is random too, with an exponential
    // distribution and a rate of 1, and the average of t^p is gamma(1 + p)
    // this is log(gamma(1 - shape)) / shape, which is Euler's constant, 0.5772, for a shape of 0
    private double LogMeanPower => GammaFunction.EulersConstant + Shape * GammaFunction.LogAboveTangent(-Shape);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at the upper
    /// end for a shape below -1.
    /// </summary>
    public double Density(double x)
    {
        // density = t^(1 + shape) * exp(-t) / scale, with the t of ExpectedAbove
        return Math.Exp(LogDensity(x));
    }

    /// <summary>
    /// The log of the density, even where the density rounds to 0. It is minus infinity outside the range.
    /// </summary>
    public double LogDensity(double x)
    {
        var z = (x - Location) / Scale;
        var y = TailShape.Straighten(z, Shape);
        if (Shape * z < -1 || double.IsNegativeInfinity(y)) return double.NegativeInfinity;

        // y is infinite at the upper end, where t^0 is still 1
        var logPower = Shape == -1 ? 0 : -(1 + Shape) * y;

        return logPower - Math.Exp(-y) - Math.Log(Scale);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        // of many independent values, the number above x has a Poisson distribution. The largest is x or less when that
        // number is 0, with probability exp(-t)
        return Math.Exp(-ExpectedAbove(x));
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x) => -ExpMinusOne(-ExpectedAbove(x));

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For the highest
    /// level in a year, <c>Quantile(0.99)</c> is the 100-year flood: a year has a chance of 1/100 to be above it.
    /// </summary>
    /// <param name="probability">
    /// Above 0 and below 1. It can be 0 for a shape above 0, and 1 for a shape below 0, where the range has that end.
    /// </param>
    public double Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));
        if ((probability == 0 && Shape <= 0) || (probability == 1 && Shape >= 0))
            throw new ArgumentOutOfRangeException(
                nameof(probability), probability, $"With a shape of {Shape}, the range has no end there");

        return AtExpectedAbove(-Math.Log(probability));
    }

    public double Sample(Random random)
    {
        // inverse transform sampling: draw a probability uniformly from the lower half, and then a side
        // NextDouble can return 0 but never 1, so 1 - NextDouble() is never 0
        var tail = (1 - random.NextDouble()) / 2;

        return AtExpectedAbove(random.NextDouble() < 0.5 ? -Math.Log(tail) : -LogOnePlus(-tail));
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>t, the expected number of values above x. It falls like exp(-y), and the shape bends y.</summary>
    private double ExpectedAbove(double x) => Math.Exp(-TailShape.Straighten((x - Location) / Scale, Shape));

    private double AtExpectedAbove(double t) => Location + Scale * TailShape.Bend(-Math.Log(t), Shape);

    private static (double Smallest, double Range) CheckedRange(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));

        var (smallest, largest) = (values[0], values[0]);
        foreach (var value in values)
        {
            smallest = Math.Min(smallest, value);
            largest = Math.Max(largest, value);
        }

        if (Rounding.IsOnlyRounding(largest - smallest, Math.Max(Math.Abs(smallest), Math.Abs(largest))))
            throw new CalculationException("values do not vary enough to fit an extreme value distribution");

        return (smallest, largest - smallest);
    }
}
