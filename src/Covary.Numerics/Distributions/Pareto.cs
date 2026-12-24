using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A value above a minimum $m$ whose tail is a power law, such as a fortune or the size of a city:
/// $P(X > x) = (m / x)^a$, for a shape $a$. With a shape of 1.16, the richest fifth of the people own 80% of the
/// wealth.
/// </summary>
/// <remarks>
/// Create it with named arguments, as in <c>new Pareto(shape: 1.16, min: 1000)</c>, because the other order compiles
/// too. For probabilities, about 12 digits are right.
/// </remarks>
public sealed record Pareto : IContinuousDistribution
{
    // log(x / min) has this distribution
    private readonly Exponential _log;

    /// <param name="shape">Above 0. A small shape gives a heavy tail.</param>
    /// <param name="min">The smallest value. Must be above 0.</param>
    public Pareto(double shape, double min)
    {
        CheckPositive(shape, nameof(shape));
        CheckPositive(min, nameof(min));

        Shape = shape;
        Min = min;
        _log = new Exponential(shape);
    }

    /// <summary>Fits the shape by maximum likelihood: no other shape makes the values more likely.</summary>
    /// <param name="values">Independent values of at least min.</param>
    /// <param name="min">
    /// The smallest value that was possible, such as the income from which tax is due. If you do not know it,
    /// <c>values.Min()</c> is the most likely one.
    /// </param>
    /// <exception cref="CalculationException">
    /// The values are all equal to min, or above it by no more than rounding, about $10^{-15}$ of it, so no shape is
    /// large enough.
    /// </exception>
    public static Pareto Fit(ReadOnlySpan<double> values, double min)
    {
        CheckValues(values, nameof(values));
        CheckPositive(min, nameof(min));

        // log(x / min) is an exponential whose rate is the shape, and Exponential.Fit makes that 1 / mean
        var sum = 0.0;
        for (var i = 0; i < values.Length; i++)
        {
            if (values[i] < min)
                throw new ArgumentException($"values[{i}] is {values[i]}, but must be at least {min}", nameof(values));

            sum += LogOnePlus((values[i] - min) / min);
        }

        var meanLog = sum / values.Length;
        if (Rounding.IsOnlyRounding(meanLog, 1))
            throw new CalculationException($"values are all {min}, or so close to it that no shape is large enough");

        return new Pareto(1 / meanLog, min);
    }

    /// <summary>The shape $a$. The smaller it is, the heavier the tail.</summary>
    public double Shape { get; }

    /// <summary>The minimum $m$, the lowest value there is.</summary>
    public double Min { get; }

    /// <summary>
    /// The mean, $am / (a - 1)$. Infinite up to $a = 1$, where a few huge values keep pulling the average up.
    /// </summary>
    // the area under x * density = shape * min^shape / x^shape, from min on
    public double Mean => Shape > 1 ? Shape * Min / (Shape - 1) : double.PositiveInfinity;

    /// <summary>
    /// The variance, $am^2 / ((a - 1)^2 (a - 2))$. Infinite up to $a = 2$, or NaN up to 1, where there is no finite
    /// mean.
    /// </summary>
    public double Variance => Shape switch
    {
        > 2 => Mean * Mean / (Shape * (Shape - 2)),
        > 1 => double.PositiveInfinity,
        _ => double.NaN
    };

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        // density = shape / x * (min / x)^shape
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below Min.</summary>
    public double LogDensity(double x)
    {
        if (x < Min) return double.NegativeInfinity;

        // when x moves by a little, log(x / min) moves by 1 / x times that, so density(x) = density of the log / x
        return _log.LogDensity(LogOfRatio(x)) - Math.Log(x);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => x <= Min ? 0 : _log.CumulativeProbability(LogOfRatio(x));

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        // (min / x)^shape, as exp(-shape * log(x / min))
        return x <= Min ? 1 : _log.ProbabilityAbove(LogOfRatio(x));
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a shape of 2
    /// and a minimum of 1, <c>Quantile(0.75)</c> is 2: a quarter of the values are more than twice the minimum.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability) => Min + Min * ExpMinusOne(_log.Quantile(probability));

    public double Sample(Random random) => Min * Math.Exp(_log.Sample(random));

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>log(x / Min), with all its digits for an x just above Min.</summary>
    private double LogOfRatio(double x) => LogOnePlus((x - Min) / Min);
}
