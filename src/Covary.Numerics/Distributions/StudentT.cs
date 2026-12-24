using Covary.Numerics.Calculus;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// Student's t distribution: how far the mean $\bar{x}$ of $n$ normal values is from the true mean $\mu$, counted in
/// standard errors that were estimated from the same sample. So $t = (\bar{x} - \mu) / (s / \sqrt{n})$, with $n - 1$
/// degrees of freedom. With a median and a scale, it also describes errors that have outliers.
/// </summary>
/// <remarks>
/// It looks like a normal with heavier tails, and gets closer to one as the degrees of freedom grow. With 1 degree of
/// freedom it is a <see cref="Cauchy"/>. The scale is not the standard deviation, which is 3.54 for 4 degrees of
/// freedom and a scale of 2.5. For probabilities, about 12 digits are right.
/// </remarks>
public sealed record StudentT : IContinuousDistribution
{
    // how far from the middle AreaBelow switches to TailArea. At 2, taking the area from 0.5 has cost about
    // 1 digit, and closer in TailArea would need many more steps
    private const double TailStart = 2;

    // the area under Curve, which has its middle at 0 and a scale of 1. Dividing by it makes the density integrate to 1
    private readonly double _wholeArea;

    /// <param name="degreesOfFreedom">
    /// At least 1. For the mean of $n$ values it is $n - 1$, because their distances from their own mean add up to 0,
    /// so $n - 1$ of them decide the last one.
    /// </param>
    public StudentT(double degreesOfFreedom)
        : this(degreesOfFreedom, median: 0, scale: 1)
    {
    }

    /// <summary>The median plus the scale times a value from <c>new StudentT(degreesOfFreedom)</c>.</summary>
    /// <param name="degreesOfFreedom">At least 1. The fewer, the heavier the tails.</param>
    /// <param name="median">The median, which is also the peak. Often called the location.</param>
    /// <param name="scale">Above 0.</param>
    public StudentT(double degreesOfFreedom, double median, double scale)
    {
        if (!double.IsFinite(degreesOfFreedom) || degreesOfFreedom < 1)
            throw new ArgumentOutOfRangeException(
                nameof(degreesOfFreedom), degreesOfFreedom, "degreesOfFreedom must be finite and at least 1");
        CheckFinite(median, nameof(median));
        CheckPositive(scale, nameof(scale));

        DegreesOfFreedom = degreesOfFreedom;
        Median = median;
        Scale = scale;

        // measure one half in two parts, from the middle to TailStart and beyond it. The other half is its mirror image
        _wholeArea = 2 * (AreaFromMiddle(TailStart) + TailArea(TailStart));
    }

    /// <summary>The degrees of freedom. The fewer there are, the heavier the tails.</summary>
    public double DegreesOfFreedom { get; }

    /// <summary>The median, which is 0 unless you give another.</summary>
    public double Median { get; }

    /// <summary>The scale, which is 1 unless you give another. It is not the standard deviation.</summary>
    public double Scale { get; }

    /// <summary>The median, or NaN for 1 degree of freedom, which has no mean.</summary>
    // for 1 degree of freedom, the average of many draws never settles down
    public double Mean => DegreesOfFreedom > 1 ? Median : double.NaN;

    /// <summary>
    /// The variance: the square of the scale times $\nu / (\nu - 2)$, for $\nu$ degrees of freedom. Infinite up to
    /// $\nu = 2$, or NaN for 1, where there is no mean to measure from.
    /// </summary>
    public double Variance => DegreesOfFreedom switch
    {
        > 2 => Scale * Scale * DegreesOfFreedom / (DegreesOfFreedom - 2),
        > 1 => double.PositiveInfinity,
        _ => double.NaN
    };

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x) => Curve((x - Median) / Scale) / _wholeArea / Scale;

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    public double LogDensity(double x) => StandardLogDensity((x - Median) / Scale) - Math.Log(Scale);

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // the slope of -(v + 1) / 2 * log(1 + z^2 / v), where z changes by 1 / scale for each 1 of x
        // far out it fades like 1 / z, so an outlier hardly pulls
        var v = DegreesOfFreedom;
        var z = (x.Value - Median) / Scale;

        return WithSlope(x, LogDensity(x.Value), -(v + 1) * z / (v + z * z) / Scale);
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
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it.
    /// <c>new StudentT(4).Quantile(0.975)</c> is 2.78, where a standard normal has 1.96.
    /// </summary>
    /// <param name="probability">Above 0 and below 1, because there is no smallest or largest value.</param>
    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // find the z above 0 that cuts off the smaller side, and mirror it, as in Normal.Quantile
        // near the middle that side is nearly a half for every z, and the area between 0 and z keeps more digits
        var smallerSide = Math.Min(probability, 1 - probability);
        // a quarter is cut off at z = 1 or closer, well inside TailStart
        // far out the density is too small for a double, and times z it is not, so multiply them as logs
        double DensityTimesZ(double z) => Math.Exp(StandardLogDensity(z) + Math.Log(z));
        var z = smallerSide < 0.25
            ? Quantiles.FindFromAbove(smallerSide, start: 1, z => AreaBelow(-z), DensityTimesZ)
            : Quantiles.Find(0.5 - smallerSide, start: 1, z => AreaFromMiddle(z) / _wholeArea, DensityTimesZ);

        return Median + Scale * (probability < 0.5 ? -z : z);
    }

    public double Sample(Random random)
    {
        // Bailey's polar method (1994): Box-Muller, as in Normal.Sample, with the random point (z1, z2) divided by an
        // estimated standard deviation
        // for v degrees of freedom, its squared radius is above s with probability (1 + s / v)^(-v / 2)
        // setting that to u, uniform between 0 and 1, gives s = v * (u^(-2 / v) - 1)
        // for a large v the power is close to 1, so work out the whole difference, as exp(-2 / v * log(u)) - 1
        // NextDouble can return 0 but never 1, so u = 1 - NextDouble() is never 0
        var u = 1 - random.NextDouble();
        var radius = Math.Sqrt(DegreesOfFreedom * ExpMinusOne(-2 / DegreesOfFreedom * Math.Log(u)));
        var angle = 2 * Math.PI * random.NextDouble();

        return Median + Scale * radius * Math.Cos(angle);
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The log density for a median of 0 and a scale of 1.</summary>
    private double StandardLogDensity(double z)
    {
        // the log of Curve(z) / _wholeArea, where the log turns the power in Curve into a factor
        var v = DegreesOfFreedom;

        return -(v + 1) / 2 * LogOnePlusSquare(z / Math.Sqrt(v)) - Math.Log(_wholeArea);
    }

    /// <summary>The probability below z, for a median of 0 and a scale of 1.</summary>
    private double AreaBelow(double z)
    {
        // half of the area lies below the median
        if (Math.Abs(z) < TailStart) return 0.5 + AreaFromMiddle(z) / _wholeArea;

        var tail = TailArea(Math.Abs(z)) / _wholeArea;

        return z < 0 ? tail : 1 - tail;
    }

    /// <summary>The shape of the density, scaled to be 1 in the middle.</summary>
    private double Curve(double x)
    {
        // curve = (1 + x^2 / v)^(-(v + 1) / 2), for v degrees of freedom. It tends to exp(-x^2 / 2) as v grows
        // at x = 4 a normal has fallen to 0.0003, but with v = 4 this is still (1 + 16 / 4)^(-2.5) = 0.018
        return PowerOfOnePlusSquare(x / Math.Sqrt(DegreesOfFreedom), -(DegreesOfFreedom + 1) / 2);
    }

    /// <summary>The area under Curve from 0 to x. Negative when x is.</summary>
    private double AreaFromMiddle(double x)
    {
        // area = curve(x) * g(x), as in ErrorFunction, where r = x^2 / (v + x^2) and
        // g(x) = x * (1 + r * (v + 1) / 3 + r^2 * (v + 1) * (v + 3) / (3 * 5) + ...)
        // as v grows, r * (v + 1) and r * (v + 3) tend to x^2, which leaves the series of a normal:
        // x + x^3 / 3 + x^5 / (3 * 5) + ...
        // for v = 1 and x = 1, r = 1/2 and g = 1 + 1/3 + 2/15 + ... = 1.5708
        // curve(1) is 1/2, so the area is 0.7854, which is atan(1)
        var r = x * x / (DegreesOfFreedom + x * x);
        var g = 0.0;
        var term = x;

        // stop when a term is too small to change the total. Within TailStart, r is at most 4/5, for about 150 terms
        for (var k = 3; g + term != g; k += 2)
        {
            g += term;
            term *= r * (DegreesOfFreedom + k - 2) / k;
        }

        return Curve(x) * g;
    }

    /// <summary>The area under Curve beyond x, for x of at least TailStart.</summary>
    private double TailArea(double x)
    {
        // area = curve(x) * (1 + x^2 / v) / (x + b1 / (x + b2 / (x + b3 / (x + ...))))
        // where b_n = n * v * (v + n - 1) / ((v + 2n - 2) * (v + 2n)), which tends to n as v grows
        // this is Gauss's continued fraction for the hypergeometric function 2F1(1/2, 1; v/2 + 1; -v / x^2)
        // take all beyond the 100th fraction to be 0, and work outwards. The error fades on the way, and for x of 2 or
        // more it ends up no larger than rounding
        var v = DegreesOfFreedom;
        var ratio = 0.0;
        for (var n = 100; n >= 1; n--)
        {
            var b = n * (v / (v + 2 * n - 2)) * ((v + n - 1) / (v + 2 * n));
            ratio = b / (x + ratio);
        }

        // curve(x) * (1 + x^2 / v), as one power
        return PowerOfOnePlusSquare(x / Math.Sqrt(v), -(v - 1) / 2) / (x + ratio);
    }

    /// <summary>(1 + z^2)^power.</summary>
    private static double PowerOfOnePlusSquare(double z, double power)
    {
        // with many degrees of freedom z is tiny. Rounding 1 + z^2 moves it by up to 1e-16, and a power of 1e10 makes
        // that an error of 1e-6, so take the log without adding the 1
        return z * z < 0.5 ? Math.Exp(power * LogOnePlus(z * z)) : Math.Pow(double.Hypot(1, z), 2 * power);
    }

    /// <summary>log(1 + z^2).</summary>
    private static double LogOnePlusSquare(double z)
    {
        // from a z of 1e154 the square is too large for a double, but Hypot(1, z) = root(1 + z^2) is not
        return z * z < 0.5 ? LogOnePlus(z * z) : 2 * Math.Log(double.Hypot(1, z));
    }
}
