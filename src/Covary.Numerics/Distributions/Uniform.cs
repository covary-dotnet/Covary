using Covary.Numerics.Calculus;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// Any number from $a$ to $b$, with no part of the range more likely than another: the density is $1 / (b - a)$. The
/// two may be equal, and then the value is always that number.
/// </summary>
public sealed record Uniform : IContinuousDistribution
{
    /// <param name="min">The lower end of the range, $a$.</param>
    /// <param name="max">The upper end of the range, $b$.</param>
    public Uniform(double min, double max)
    {
        CheckFinite(min, nameof(min));

        // max - min is not finite if max is NaN or infinite, or if the two are too far apart for a double
        if (max < min || !double.IsFinite(max - min))
            throw new ArgumentOutOfRangeException(
                nameof(max), max, $"max must be finite, not below min, which is {min}, and not too far above it");

        Min = min;
        Max = max;
    }

    /// <summary>The lower end of the range, $a$.</summary>
    public double Min { get; }

    /// <summary>The upper end of the range, $b$.</summary>
    public double Max { get; }

    /// <summary>The mean, $(a + b) / 2$.</summary>
    public double Mean => Min + (Max - Min) / 2;

    /// <summary>The variance, $(b - a)^2 / 12$.</summary>
    public double Variance
    {
        get
        {
            // the variance is the average squared distance from the mean
            // the mean is in the middle, so the distance d is anything from 0 to h, all equally likely
            // the area under d^2 from 0 to h is h^3 / 3, and dividing by the width h gives the average, h^2 / 3
            var h = (Max - Min) / 2;

            return h * h / 3;
        }
    }

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    /// <exception cref="CalculationException">Min and Max are equal, so there is no density.</exception>
    public double Density(double x)
    {
        if (Min == Max) throw new CalculationException("A range with no width has no density");

        if (double.IsNaN(x)) return double.NaN;
        if (x < Min || x > Max) return 0;

        // a probability is an area under the density, and the density integrates to 1, so density * (Max - Min) = 1
        // from 0 to 0.5 the density is 2, and an interval 0.1 wide has the probability 2 * 0.1 = 0.2
        // a single number has no width, so its probability is 0
        return 1 / (Max - Min);
    }

    /// <summary>The log of the density at $x$, which is minus infinity outside the range.</summary>
    /// <exception cref="CalculationException">Min and Max are equal, so there is no density.</exception>
    public double LogDensity(double x) => Math.Log(Density(x));

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x) => WithSlope(x, LogDensity(x.Value), 0);

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x < Min) return 0;
        if (x >= Max) return 1;

        // the area under the density from Min to x, which is the share of the range that lies below x
        return (x - Min) / (Max - Min);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x < Min) return 1;
        if (x >= Max) return 0;

        return (Max - x) / (Max - Min);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. From 2 to 6,
    /// <c>Quantile(0.25)</c> is 3.
    /// </summary>
    /// <param name="probability">From 0 to 1. 0 gives Min and 1 gives Max.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // go that share of the width from the closer end. Going all the way from Min could round to just beside Max
        var width = Max - Min;

        return probability < 0.5 ? Min + width * probability : Max - width * (1 - probability);
    }

    public double Sample(Random random)
    {
        // NextDouble is uniform from 0 to 1. Stretch it to the width of the range, then move it to start at Min
        return Min + (Max - Min) * random.NextDouble();
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
