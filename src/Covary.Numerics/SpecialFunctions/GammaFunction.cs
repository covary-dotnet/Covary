using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The gamma function, $\Gamma(x) = \int_0^\infty t^{x-1} e^{-t}\,dt$ for $x$ above 0. It carries factorials on to
/// numbers in between: $\Gamma(5) = 4! = 24$, and $\Gamma(3.5) \approx 3.32$.
/// </summary>
public static class GammaFunction
{
    // from here on, the first terms that StirlingCorrection, Digamma and Trigamma leave out, 0.002 / x^11,
    // 0.02 / x^12 and 0.25 / x^13, are at most about 2e-16
    private const double StirlingStart = 15;

    // from about here on, AreasNearNormal is more accurate than the series, which adds up thousands of rounded terms.
    // Within 6 standard deviations of the mean, the errors here are 4e-14 and 7e-14. At 1e7 they are 3e-13 and 3e-14
    private const double LargeShape = 5e7;

    /// <summary>How far 1 + 1/2 + 1/3 + ... + 1/n is above log(n) for a large n. Digamma(1) is minus this.</summary>
    internal const double EulersConstant = 0.57721566490153286;

    // how far from 0 the series in LogAboveTangent is used
    private const double SeriesWidth = 0.02;

    /// <summary>
    /// The log of $\Gamma(x)$, because $\Gamma(172)$ is already too large for a double. The error is at most about
    /// $10^{-14}$, or $10^{-14}$ of the answer if that is above 1.
    /// </summary>
    /// <param name="x">Above 0.</param>
    public static double Log(double x)
    {
        CheckPositive(x, nameof(x));

        // the log is 0 at 1 and 2. Close to them the parts of Stirling's formula cancel, and leave only rounding
        // so take the series around 1, and gamma(2 + u) = (1 + u) * gamma(1 + u)
        if (Math.Abs(x - 1) <= SeriesWidth) return LogNearOne(x - 1);
        if (Math.Abs(x - 2) <= SeriesWidth) return LogOnePlus(x - 2) + LogNearOne(x - 2);

        // Stirling's formula: gamma(x) = root(2 * pi / x) * (x / e)^x * exp(correction)
        return (x - 0.5) * Math.Log(x) - x + 0.5 * Math.Log(2 * Math.PI) + StirlingCorrection(x);
    }

    /// <summary>
    /// The digamma function $\psi(x) = \Gamma'(x) / \Gamma(x)$: the derivative of the log of $\Gamma(x)$, which is
    /// close to $\log(x)$ for a large $x$. Fitting a gamma or a beta distribution to data needs it.
    /// </summary>
    /// <param name="x">Not 0, -1, -2, ..., where the function is infinite.</param>
    /// <remarks>
    /// The error is at most about $10^{-14}$, or $10^{-14}$ of the answer if that is larger than 1. Close to a root,
    /// such as 1.4616, that is 14 decimal places and not 14 digits.
    /// </remarks>
    public static double Digamma(double x)
    {
        CheckFinite(x, nameof(x));
        if (x <= 0 && double.IsInteger(x))
            throw new ArgumentOutOfRangeException(
                nameof(x), x, "x must not be 0 or a negative whole number, where digamma is infinite");

        // gamma(x) * gamma(1 - x) = pi / sin(pi * x), and the derivative of the log of both sides gives this
        // TanPi(x) is tan(pi * x) without rounding pi * x, which would lose the digits close to a whole number
        if (x < 0) return Digamma(1 - x) - Math.PI / double.TanPi(x);

        // gamma(x + 1) = x * gamma(x) gives digamma(x) = digamma(x + 1) - 1 / x
        // the series below needs a large x, so take steps of 1 until it is large enough
        var steps = 0.0;
        for (; x < StirlingStart; x++)
        {
            steps += 1 / x;
        }

        // the derivative of each part of Log, where the correction gives
        // -1 / (12 * x^2) + 1 / (120 * x^4) - 1 / (252 * x^6) + 1 / (240 * x^8) - 1 / (132 * x^10) + ...
        var s = 1 / (x * x);
        var correction = -s * (1 / 12.0 - s * (1 / 120.0 - s * (1 / 252.0 - s * (1 / 240.0 - s / 132))));

        return Math.Log(x) - 1 / (2 * x) + correction - steps;
    }

    /// <summary>
    /// The trigamma function $\psi'(x)$: the derivative of <see cref="Digamma"/>, which is close to $1 / x$ for a large
    /// $x$. It is also the variance of the log of a draw from a gamma distribution with this shape.
    /// </summary>
    /// <param name="x">Not 0, -1, -2, ..., where the function is infinite.</param>
    /// <remarks>
    /// The error is at most about $10^{-14}$ of the answer. Closer to 0 than about $10^{-154}$, but not at 0, the
    /// answer is too large for a double, and this returns infinity.
    /// </remarks>
    public static double Trigamma(double x)
    {
        CheckFinite(x, nameof(x));
        if (x <= 0 && double.IsInteger(x))
            throw new ArgumentOutOfRangeException(
                nameof(x), x, "x must not be 0 or a negative whole number, where trigamma is infinite");

        // the derivative of each line of Digamma. Here it is that of digamma(1 - x) - pi / tan(pi * x)
        if (x < 0)
        {
            var ratio = Math.PI / double.SinPi(x);
            return ratio * ratio - Trigamma(1 - x);
        }

        // trigamma(x) = trigamma(x + 1) + 1 / x^2
        var steps = 0.0;
        for (; x < StirlingStart; x++)
        {
            steps += 1 / (x * x);
        }

        // the derivative of the series in Digamma, which is
        // 1 / x + 1 / (2 * x^2) + 1 / (6 * x^3) - 1 / (30 * x^5) + 1 / (42 * x^7) - 1 / (30 * x^9) + 5 / (66 * x^11)
        var s = 1 / (x * x);
        var correction = s / x * (1 / 6.0 - s * (1 / 30.0 - s * (1 / 42.0 - s * (1 / 30.0 - s * 5 / 66))));

        return 1 / x + s / 2 + correction + steps;
    }

    /// <summary>
    /// How far log(gamma(1 + u)) is above its tangent at 0, -0.5772 * u, divided by u^2. The average of t^u is
    /// gamma(1 + u), if t has an exponential distribution with a rate of 1.
    /// </summary>
    internal static double LogAboveTangent(double u)
    {
        if (Math.Abs(u) > SeriesWidth) return (Log(1 + u) + EulersConstant * u) / (u * u);

        // log(gamma(1 + u)) = -0.5772 * u + zeta(2) / 2 * u^2 - zeta(3) / 3 * u^3 + ..., where zeta(k) is
        // 1 + 1 / 2^k + 1 / 3^k + ... The first term left out is 0.11 * u^7, which is 2e-13 of the answer
        return 0.822467033424 - u * (0.400685634387 - u * (0.270580808428 - u * (0.207385551029
            - u * (0.169557176997 - u * (0.144049896769 - u * 0.125509669525)))));
    }

    /// <summary>log(gamma(1 + u)) from the series around 0, where it is close to its tangent, -0.5772 * u.</summary>
    internal static double LogNearOne(double u) => u * (u * LogAboveTangent(u) - EulersConstant);

    /// <summary>
    /// log(gamma(1 + 2u) / gamma(1 + u)^2) / u^2, for the variance of t^u. Near 0 the ratio is close to 1.
    /// </summary>
    internal static double LogRatioOfMoments(double u)
    {
        // the tangents cancel: -0.5772 * 2u is twice -0.5772 * u
        return 4 * LogAboveTangent(2 * u) - 2 * LogAboveTangent(u);
    }

    /// <summary>
    /// The regularised lower incomplete gamma function $P(a, x)$, for a shape $a$: the share of the area under
    /// $t^{a-1} e^{-t}$ that lies below $x$. It is the cumulative distribution function of a gamma distribution with a
    /// rate of 1.
    /// </summary>
    /// <param name="shape">Above 0.</param>
    /// <param name="x">At least 0.</param>
    /// <remarks>About 12 digits are right, for answers down to $10^{-290}$.</remarks>
    public static double RegularizedLower(double shape, double x)
    {
        CheckPositive(shape, nameof(shape));
        if (x < 0) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be at least 0");

        if (shape >= LargeShape) return AreasNearNormal(shape, x).Below;

        return x < shape + 1 ? LowerSeries(shape, x) : 1 - UpperFraction(shape, x);
    }

    /// <summary>
    /// The regularised upper incomplete gamma function $Q(a, x) = 1 - P(a, x)$, for a shape $a$: the share of the area
    /// that lies above $x$. It keeps the digits of a small answer, which <c>1 - RegularizedLower(shape, x)</c> would
    /// lose.
    /// </summary>
    /// <param name="shape">Above 0.</param>
    /// <param name="x">At least 0.</param>
    /// <remarks>As accurate as <see cref="RegularizedLower"/>.</remarks>
    public static double RegularizedUpper(double shape, double x)
    {
        CheckPositive(shape, nameof(shape));
        if (x < 0) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be at least 0");

        if (shape >= LargeShape) return AreasNearNormal(shape, x).Above;

        // for a small shape nearly all of the area is close to 0, and 1 minus the share below x would lose the rest
        if (x < shape + 1) return shape < 1 ? UpperSeries(shape, x) : 1 - LowerSeries(shape, x);

        return UpperFraction(shape, x);
    }

    /// <summary>
    /// The log of x^shape * exp(-x) / gamma(shape), which is x times the density of a gamma distribution.
    /// </summary>
    internal static double LogDensityTimesX(double shape, double x)
    {
        // x^shape and gamma(shape) are both too large for a double from a shape of about 170
        // put in Stirling's formula for gamma(shape), and what the two leave behind is exp(-Deviance)
        return 0.5 * Math.Log(shape / (2 * Math.PI)) - Deviance(shape, x) - StirlingCorrection(shape);
    }

    /// <summary>The log of gamma(x) divided by root(2 * pi / x) * (x / e)^x. It is close to 1 / (12 * x).</summary>
    internal static double StirlingCorrection(double x)
    {
        // gamma(x + 1) = x * gamma(x), as 5! = 5 * 4!, and putting Stirling's formula into both sides gives
        // correction(x) = correction(x + 1) + (x + 1/2) * log(1 + 1 / x) - 1
        // the series below needs a large x, so take steps of 1 until it is large enough
        var steps = 0.0;
        for (; x < StirlingStart; x++)
        {
            steps += (x + 0.5) * Math.Log(1 + 1 / x) - 1;
        }

        // correction = 1 / (12 * x) - 1 / (360 * x^3) + 1 / (1260 * x^5) - 1 / (1680 * x^7) + 1 / (1188 * x^9) - ...
        // the rule above decides these numbers. For a large x its right side adds about 1 / (12 * x^2) in each step,
        // and 1 / (12 * x) falls by just that much from x to x + 1
        var s = 1 / (x * x);
        var series = (1 / 12.0 - s * (1 / 360.0 - s * (1 / 1260.0 - s * (1 / 1680.0 - s / 1188)))) / x;

        return steps + series;
    }

    /// <summary>a * log(a / x) + x - a, which is 0 at x = a and grows on both sides of it.</summary>
    internal static double Deviance(double a, double x)
    {
        var v = (a - x) / (a + x);

        // two logs, because a / x can be too large or too small for a double
        if (Math.Abs(v) is not (<= 1 / 3.0)) return a * (Math.Log(a) - Math.Log(x)) + x - a;

        // for x between a / 2 and 2a the two parts nearly cancel. For a = 1,000,000 and x = 1,001,000 they are
        // -999.5 and 1000, so do it on paper: a / x = (1 + v) / (1 - v), with the log 2 * (v + v^3 / 3 + v^5 / 5 + ...)
        // x - a = -v * (a + x), and adding it to the first term, 2 * a * v, leaves v * (a - x)
        var total = 0.0;
        var next = v * (a - x);
        var power = 2 * a * v;
        for (var k = 3; total + next != total; k += 2)
        {
            total += next;
            power *= v * v;
            next = power / k;
        }

        return total;
    }

    /// <summary>The share of the area below x, for x below shape + 1.</summary>
    private static double LowerSeries(double shape, double x)
    {
        if (x == 0) return 0;
        if (shape < 1e-300) return 1; // all of the area is at 0, and 1 / shape can be infinite

        // with a = shape, share = x * density * (1 / a + x / (a * (a + 1)) + x^2 / (a * (a + 1) * (a + 2)) + ...)
        // for a = 1 this is x * exp(-x) * (1 + x / 2 + x^2 / 6 + ...) = exp(-x) * (exp(x) - 1) = 1 - exp(-x)
        var sum = 0.0;
        var term = 1 / shape;
        for (var n = 1; sum + term != sum; n++)
        {
            sum += term;
            term *= x / (shape + n);
        }

        // rounding can bring a share of nearly 1 just above it
        return Math.Min(Math.Exp(LogDensityTimesX(shape, x)) * sum, 1);
    }

    /// <summary>The share of the area above x, for a shape below 1 and x below shape + 1.</summary>
    private static double UpperSeries(double shape, double x)
    {
        // with a = shape, integrate t^(a - 1) * exp(-t) = t^(a - 1) * (1 - t + t^2 / 2! - ...) term by term
        // share below = power * (1 - a * rest), with power = x^a / gamma(1 + a), which is close to 1 for a small a,
        // and rest = x / (a + 1) - x^2 / (2! * (a + 2)) + x^3 / (3! * (a + 3)) - ...
        // so the share above is (1 - power) + power * a * rest, and ExpMinusOne keeps the digits of 1 - power
        var rest = 0.0;
        var term = x;
        for (var n = 1; rest + term / (shape + n) != rest; n++)
        {
            rest += term / (shape + n);
            term *= -x / (n + 1);
        }

        var logPower = shape * Math.Log(x) - LogNearOne(shape);

        return -ExpMinusOne(logPower) + Math.Exp(logPower) * shape * rest;
    }

    /// <summary>The share of the area above x, for x of at least shape + 1.</summary>
    private static double UpperFraction(double shape, double x)
    {
        if (double.IsPositiveInfinity(x)) return 0;

        // with a = shape, integrating by parts again and again gives the share as
        // x * density / (x + 1 - a + 1 * (a - 1) / (x + 3 - a + 2 * (a - 2) / (x + 5 - a + ...)))
        // for a = 1 the second part is 0, which leaves x * exp(-x) / x = exp(-x)
        var b0 = x + 1 - shape;
        var fraction = ContinuedFraction.Evaluate(b0, n => (n * (shape - n), b0 + 2 * n));

        return Math.Exp(LogDensityTimesX(shape, x)) / fraction;
    }

    /// <summary>
    /// The shares of the area below and above x for a large shape, where a gamma is nearly normal. This is the uniform
    /// expansion of Temme (1979), and takes the same time for every shape.
    /// </summary>
    private static (double Below, double Above) AreasNearNormal(double shape, double x)
    {
        if (double.IsPositiveInfinity(x)) return (1, 0);

        // with a = shape, the density times x is exp(-Deviance) times a constant, and near the mean the deviance is
        // (x - a)^2 / (2 * a). So use a new axis where it is z^2 everywhere, and the curve is exp(-z^2), as in a normal
        var deviance = Deviance(shape, x);
        var z = Math.CopySign(Math.Sqrt(deviance), x - shape);
        var height = Math.Exp(-deviance) / Math.Sqrt(2 * Math.PI * shape);
        if (height == 0) return x < shape ? (0, 1) : (1, 0);

        // the new axis is stretched a little more on one side of the mean. With h = z * root(2 / a), it goes by
        // x / a = 1 + h + h^2 / 3 + h^3 / 36 - h^4 / 270 + ..., from h^2 / 2 = x / a - 1 - log(x / a)
        // so a step in log(x) is h / (x / a - 1) = 1 - h / 3 + h^2 / 12 - 2 * h^3 / 135 + h^4 / 864 + ... steps in h
        // the 1 gives a normal area, and the rest, h * stretch, integrates by parts to height * stretch
        var h = z * Math.Sqrt(2 / shape);
        var stretch = -1 / 3.0 + h * (1 / 12.0 - h * (2 / 135.0 - h / 864));

        return (ErrorFunction.Erfc(-z) / 2 - height * stretch, ErrorFunction.Erfc(z) / 2 + height * stretch);
    }
}
