using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A normal (Gaussian) distribution $N(\mu, \sigma^2)$ with the mean $\mu$ and the variance $\sigma^2$, the bell curve
/// with the density $e^{-(x - \mu)^2 / 2\sigma^2} / \sqrt{2\pi\sigma^2}$. With a variance of 0 the value is always the
/// mean.
/// </summary>
/// <remarks>For probabilities, about 12 digits are right, for answers down to $10^{-300}$.</remarks>
public sealed record Normal : IContinuousDistribution
{
    // z, with a mean of 0 and a standard deviation of 1
    internal static readonly Normal Standard = new(0, 1);

    // the lowest z that Quantile starts from. The area below it is 3e-316, and soon after that it rounds to 0
    private const double LowestStart = -38;

    // each step about squares the relative error of Quantile: at worst 4e-3 after two, 1e-6, 1e-13, and then only
    // rounding
    private const int NewtonSteps = 5;

    private const string NoDensity = "A distribution with a variance of 0 has no density";

    private Normal(double mean, double variance)
    {
        CheckFinite(mean, nameof(mean));
        CheckNotNegative(variance, nameof(variance));

        Mean = mean;
        Variance = variance;
    }

    /// <summary>
    /// A normal distribution from its mean and its standard deviation. For heights with a mean of 170 and a standard
    /// deviation of 10, about 95% are from 150 to 190.
    /// </summary>
    public static Normal FromStandardDeviation(double mean, double standardDeviation)
    {
        CheckNotNegative(standardDeviation, nameof(standardDeviation));

        return new Normal(mean, standardDeviation * standardDeviation);
    }

    /// <summary>
    /// A normal distribution from its mean and its variance, the square of the standard deviation. So
    /// <c>FromVariance(170, 100)</c> is <c>FromStandardDeviation(170, 10)</c>.
    /// </summary>
    public static Normal FromVariance(double mean, double variance) => new(mean, variance);

    /// <summary>
    /// Fits by maximum likelihood, so the variance divides by $n$: for $n - 1$, write
    /// <c>Normal.FromVariance(values.Mean(), values.SampleVariance())</c>. No other normal makes the values more
    /// likely.
    /// </summary>
    /// <param name="values">Independent values, at least two that differ.</param>
    /// <exception cref="CalculationException">
    /// The values do not vary by more than rounding, about $10^{-15}$ of their size.
    /// </exception>
    public static Normal Fit(ReadOnlySpan<double> values)
    {
        // maximum likelihood: multiply the densities of all n values, and take the parameters with the largest product
        // its log is -sum_i((x_i - mean)^2) / (2 * variance) - n / 2 * log(variance) + a constant
        // the derivative with respect to the mean is 0 at the average, and that with respect to the variance,
        // sum_i((x_i - mean)^2) / (2 * variance^2) - n / (2 * variance), at the average squared distance from it
        var mean = values.Mean();
        var variance = values.PopulationVariance();

        // a smaller variance would then always be more likely, without end
        if (Rounding.IsOnlyRounding(Math.Sqrt(variance), mean))
            throw new CalculationException("values do not vary enough to fit a normal distribution");

        return new Normal(mean, variance);
    }

    public double Mean { get; }
    public double Variance { get; }
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    /// <exception cref="CalculationException">The variance is 0, so there is no density.</exception>
    public double Density(double x)
    {
        if (Variance == 0) throw new CalculationException(NoDensity);

        // density = exp(-z^2 / 2) / root(2 * pi * variance), where z = (x - mean) / root(variance)
        // z (the z-score) counts how many standard deviations x is from the mean
        // exp(-z^2 / 2) makes the bell: 1 at the mean, 0.61 at z = 1 and 0.14 at z = 2, the same on both sides
        // the area under that bell is root(2 * pi * variance), so dividing by it makes the density integrate to 1
        var z = (x - Mean) / StandardDeviation;

        return ErrorFunction.ExpOfSquare(-0.5, z) / (Math.Sqrt(2 * Math.PI) * StandardDeviation);
    }

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    /// <exception cref="CalculationException">The variance is 0, so there is no density.</exception>
    public double LogDensity(double x)
    {
        if (Variance == 0) throw new CalculationException(NoDensity);

        // the log of the formula in Density undoes the exp, and turns the division by a root into minus half a log
        var z = (x - Mean) / StandardDeviation;

        return -0.5 * (z * z + Math.Log(2 * Math.PI) + Math.Log(Variance));
    }

    /// <summary>
    /// The same with its derivative, for a gradient: the log of this prior on every weight is
    /// <c>weights.Map(prior.LogDensity).Sum()</c>. Where the density is 0, the derivative is 0 too.
    /// </summary>
    public Dual LogDensity(Dual x)
    {
        // the slope of -(x - mean)^2 / (2 * variance): 0 at the mean, and steeper with every step away from it
        return WithSlope(x, LogDensity(x.Value), (Mean - x.Value) / Variance);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (double.IsNaN(x)) return double.NaN;

        // with no variance, all the probability sits on the mean
        if (Variance == 0) return x < Mean ? 0 : 1;

        // counted in standard deviations from the mean, every normal is the same curve: the standard normal,
        // with a mean of 0 and a variance of 1. The probability is the area under that curve to the left of z
        // for heights with a mean of 170 and a standard deviation of 10, 180 is at z = 1, and 84% of them are below it
        return AreaBelow((x - Mean) / StandardDeviation);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (Variance == 0) return 1 - CumulativeProbability(x);

        // the curve is the same on both sides of the mean, so the area above z is the area below -z
        // 1 - CumulativeProbability(x) would lose the digits of a small answer
        return AreaBelow((Mean - x) / StandardDeviation);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For heights with a
    /// mean of 170 and a standard deviation of 10, <c>Quantile(0.975)</c> is 189.6: 97.5% of people are shorter.
    /// </summary>
    /// <param name="probability">Above 0 and below 1, because a normal has no smallest or largest value.</param>
    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // AreaBelow keeps the digits of a small area, so find the z that cuts off the smaller side, and mirror it
        // no formula gives z, so start from one that is too low: for a z up to 0, the area below z is at most
        // exp(-z^2 / 2) / 2. For 0.025 that gives -2.45, and the answer is -1.96
        var smallerSide = Math.Min(probability, 1 - probability);
        var z = Math.Max(-Math.Sqrt(-2 * Math.Log(2 * smallerSide)), LowestStart);

        // Newton's method on the log of the area, which has the derivative density / area. That only falls as z grows,
        // so the log is concave and its tangents lie above it. From a z that is too low, the tangent reaches
        // log(smallerSide) before the curve does, so z climbs and, apart from rounding, never passes the answer
        // for 0.025: -2.4477, -1.9986, -1.96024, -1.959964
        for (var step = 0; step < NewtonSteps; step++)
        {
            var area = AreaBelow(z);
            z += Math.Log(smallerSide / area) * area / Standard.Density(z);
        }

        return Mean + StandardDeviation * (probability < 0.5 ? z : -z);
    }

    public double Sample(Random random)
    {
        var (radius, angle) = RandomPoint(random);

        // this is z1. z2 = radius * sin(angle) is not used
        var z = radius * Math.Cos(angle);

        return Mean + StandardDeviation * z;
    }

    /// <summary>
    /// Draws many values, two from each random point, so a seed gives other values than repeated calls of
    /// <c>Sample(random)</c>.
    /// </summary>
    public double[] Sample(Random random, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);

        var draws = new double[count];
        for (var i = 0; i < count; i += 2)
        {
            var (radius, angle) = RandomPoint(random);
            var (sin, cos) = Math.SinCos(angle);

            draws[i] = Mean + StandardDeviation * (radius * cos);
            if (i + 1 < count) draws[i + 1] = Mean + StandardDeviation * (radius * sin);
        }

        return draws;
    }

    /// <summary>A random point in the plane, whose two coordinates are independent standard normals.</summary>
    private static (double Radius, double Angle) RandomPoint(Random random)
    {
        // Box-Muller: pick a random point (z1, z2) in the plane, where z1 and z2 are independent standard normals
        // its squared radius is above s with probability exp(-s / 2), and every angle is equally likely
        // setting that probability to u, uniform between 0 and 1, gives radius = root(-2 * log(u))
        // NextDouble can return 0 but never 1, so u = 1 - NextDouble() keeps log(0) out
        var radius = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble()));
        var angle = 2 * Math.PI * random.NextDouble();

        return (radius, angle);
    }

    /// <summary>The area under the standard normal curve to the left of z.</summary>
    private static double AreaBelow(double z)
    {
        // with t = z / root(2), exp(-z^2 / 2) becomes exp(-t^2), the curve of the error function
        if (z > -2) return ErrorFunction.Erfc(-z / Math.Sqrt(2)) / 2;

        // further out, rounding t would cost digits: up to 5e-14 of the area near z = -20. The density takes z itself
        var density = Standard.Density(z);

        return density == 0 ? 0 : density * AreaAboveOverDensity(-z);
    }

    /// <summary>
    /// The area under the standard normal curve above z, for z of at least 0, divided by the density at z. This is
    /// Mills's ratio. It falls like 1 / z, so it has a value where both round to 0.
    /// </summary>
    internal static double AreaAboveOverDensity(double z) =>
        Math.Sqrt(2) * ErrorFunction.TailOverHeight(z / Math.Sqrt(2));
}
