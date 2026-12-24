using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The exponential integrals $E_1(x) = \int_x^\infty e^{-t} / t\,dt$ and
/// $\mathrm{Ei}(x) = \int_{-\infty}^x e^t / t\,dt$, and the logarithmic integral
/// $\mathrm{li}(x) = \int_0^x dt / \log t$. $E_1$ gives how far the water sinks around a pumped well, and
/// $\mathrm{li}(x)$ is close to the number of primes up to $x$.
/// </summary>
public static class ExponentialIntegral
{
    internal const double EulersConstant = 0.57721566490153286;

    // for Fraction, which needs more of them closer to 0. At z = 1, the closest used here, 100 leave 1e-16
    private const int Steps = 100;

    // from here on, the smallest term of the series in LargeEi is below 1e-16
    private const double LargeStart = 40;

    /// <summary>
    /// The exponential integral $E_1(x)$: the area under $e^{-t} / t$ for $t$ from $x$ to infinity. $E_1(1) = 0.2194$,
    /// and $E_1(x) = -\mathrm{Ei}(-x)$.
    /// </summary>
    /// <param name="x">Above 0. It can be infinity, where E1 is 0.</param>
    /// <remarks>
    /// About 15 digits are right, for answers down to $10^{-307}$. From about $x = 739$ the answer is 0.
    /// </remarks>
    public static double E1(double x)
    {
        if (x is not > 0)
            throw new ArgumentOutOfRangeException(
                nameof(x), x, "x must be above 0. For a negative x, use Ei");
        if (double.IsPositiveInfinity(x)) return 0;

        // from 1 on, the parts of the series cancel more and more
        return x < 1
            ? -(EulersConstant + Math.Log(x) + Series(-x).Real)
            : Math.Exp(-x) * Fraction(x).Real;
    }

    /// <summary>
    /// The exponential integral $\mathrm{Ei}(x)$: the area under $e^t / t$ for $t$ from minus infinity to $x$.
    /// $\mathrm{Ei}(1) = 1.8951$, and $\mathrm{Ei}(-1) = -E_1(1) = -0.2194$.
    /// </summary>
    /// <param name="x">Not 0, where $\mathrm{Ei}$ is minus infinity. It can be infinite.</param>
    /// <remarks>
    /// About 15 digits are right. Close to the zero at 0.3725 that is 15 decimal places and not 15 digits. Above about
    /// $x = 716$ the answer is infinity. For $x$ above 0 the area is the Cauchy principal value: leave out $t$ from
    /// $-h$ to $h$, where the curve is infinite, and let $h$ go to 0.
    /// </remarks>
    public static double Ei(double x)
    {
        CheckNotNaN(x, nameof(x));
        if (x == 0)
            throw new ArgumentOutOfRangeException(nameof(x), x, "x must not be 0, where Ei is minus infinity");

        if (x < 0) return -E1(-x);
        return x < LargeStart ? EulersConstant + Math.Log(x) + Series(x).Real : LargeEi(x);
    }

    /// <summary>
    /// The logarithmic integral $\mathrm{li}(x) = \mathrm{Ei}(\log x)$: the area under $1 / \log t$ for $t$ from 0 to
    /// $x$. This is $\mathrm{li}$, with $\mathrm{li}(2) = 1.0452$, and not the $\mathrm{Li}$ that starts at 2, which is
    /// $\mathrm{li}(x) - \mathrm{li}(2)$.
    /// </summary>
    /// <param name="x">At least 0, but not 1, where $\mathrm{li}$ is minus infinity. It can be infinity.</param>
    /// <remarks>
    /// About 13 digits are right, or 15 for $x$ from $10^{-10}$ to $10^{10}$. Close to the zero at 1.4513 that is 15
    /// decimal places and not 15 digits. For $x$ above 1 the area is a principal value, as in <see cref="Ei"/>.
    /// </remarks>
    public static double LogarithmicIntegral(double x)
    {
        if (x is not >= 0) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be at least 0");
        if (x == 1)
            throw new ArgumentOutOfRangeException(nameof(x), x, "x must not be 1, where li is minus infinity");

        // put t = exp(u). Then 1 / log(t) * dt = exp(u) / u * du
        return Ei(Math.Log(x));
    }

    /// <summary>z + z^2 / (2 * 2!) + z^3 / (3 * 3!) + ..., which is Ei(z) - log(z) - Euler's constant.</summary>
    internal static Complex Series(Complex z)
    {
        // exp(t) / t = 1 / t + 1 + t / 2! + t^2 / 3! + ..., and the integral of 1 / t is log(t)
        // the area starts at minus infinity, and that leaves Euler's constant
        var sum = Complex.Zero;
        var power = z;
        var term = z;

        // stop when a term is too small to change the total
        for (var k = 2; sum + term != sum; k++)
        {
            sum += term;
            power *= z / k;
            term = power / k;
        }

        return sum;
    }

    /// <summary>
    /// exp(z) * z^(-shape) times the area under exp(-t) * t^(shape - 1) beyond z, for a z that is not close to 0 or to
    /// the negative numbers. For a shape of 0 it is exp(z) * E1(z).
    /// </summary>
    internal static Complex Fraction(Complex z, double shape = 0)
    {
        // integrating by parts again and again gives 1 / (z + 1 - 1 / (z + 3 - 4 / (z + 5 - 9 / (z + 7 - ...))))
        // for a shape of 0, and for any other the fraction of RegularizedUpper in GammaFunction
        // ContinuedFraction takes only doubles, so work it out here, from the far end
        // at z = 10 it is 1 / (11 - 1 / (13 - 0.28)) = 0.0916
        var bottom = z + (2 * Steps + 1 - shape);
        for (var n = Steps; n > 0; n--)
        {
            bottom = z + (2 * n - 1 - shape) - n * (n - shape) / bottom;
        }

        return 1 / bottom;
    }

    private static double LargeEi(double x)
    {
        if (double.IsPositiveInfinity(x)) return x;

        // integrating by parts gives exp(x) / x * (1 + 1! / x + 2! / x^2 + 3! / x^3 + ...)
        // the terms shrink until k = x and then grow without end, so this works only if they get small enough first
        var sum = 0.0;
        var term = 1.0;
        for (var k = 1; sum + term != sum; k++)
        {
            sum += term;
            term *= k / x;
        }

        // exp(x) is too large for a double a little before exp(x) / x is
        var half = Math.Exp(x / 2);
        return half / x * sum * half;
    }
}
