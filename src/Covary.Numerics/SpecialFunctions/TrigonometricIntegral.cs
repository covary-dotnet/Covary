using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The sine integral $\mathrm{Si}(x) = \int_0^x \sin(t) / t\,dt$, the cosine integral
/// $\mathrm{Ci}(x) = -\int_x^\infty \cos(t) / t\,dt$, and the Fresnel integrals $S(x) = \int_0^x \sin(\pi t^2 / 2)\,dt$
/// and $C(x)$, with a cosine. Where a curve jumps from -1 to 1, its Fourier series overshoots to about
/// $\tfrac{2}{\pi} \mathrm{Si}(\pi) \approx 1.18$, however many terms you add.
/// </summary>
public static class TrigonometricIntegral
{
    // from here on, the terms of the series would cancel more and more, and the fraction has steps to spare
    private const double FractionStart = 3;

    // the same for S and C, whose z is then 3.5 * i
    private const double FresnelTailStart = 1.5;

    /// <summary>
    /// The sine integral $\mathrm{Si}(x)$: the area under $\sin(t) / t$ for $t$ from 0 to $x$.
    /// $\mathrm{Si}(\pi) = 1.8519$, and $\mathrm{Si}(-x) = -\mathrm{Si}(x)$. The curve is not the sinc of signal
    /// processing, which is $\sin(\pi t) / (\pi t)$.
    /// </summary>
    /// <param name="x">It can be infinite. $\mathrm{Si}$ is $\pi / 2$ at infinity.</param>
    /// <remarks>About 15 digits are right.</remarks>
    public static double Si(double x)
    {
        CheckNotNaN(x, nameof(x));

        return Math.CopySign(CiAndSi(Math.Abs(x)).Imaginary, x);
    }

    /// <summary>
    /// The cosine integral $\mathrm{Ci}(x)$: minus the area under $\cos(t) / t$ for $t$ from $x$ to infinity.
    /// $\mathrm{Ci}(1) = 0.3374$.
    /// </summary>
    /// <param name="x">Above 0. It can be infinity, where Ci is 0.</param>
    /// <remarks>
    /// For a large $x$ it is a wave of height $1 / x$. The error is at most about $3 \times 10^{-15}$ of that height,
    /// or $10^{-15}$ of the answer for $x$ below 0.5. Close to a zero, such as 0.6165, it is a larger share of
    /// $\mathrm{Ci}$, which is nearly 0.
    /// </remarks>
    public static double Ci(double x)
    {
        if (x is not > 0) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be above 0");

        return CiAndSi(x).Real;
    }

    /// <summary>
    /// The Fresnel integral $S(x)$: the area under $\sin(\tfrac{\pi}{2} t^2)$ for $t$ from 0 to $x$. $S(1) = 0.4383$,
    /// and $S(-x) = -S(x)$. With $C$ it draws the spiral that gives the light behind an edge, or a bend that tightens
    /// evenly.
    /// </summary>
    /// <param name="x">It can be infinite. $S$ is $1 / 2$ at infinity.</param>
    /// <remarks>
    /// About 15 digits are right. Some books leave out the $\pi / 2$. The area under $\sin(t^2)$ from 0 to $x$ is
    /// $\sqrt{\pi / 2} S(x \sqrt{2 / \pi})$.
    /// </remarks>
    public static double FresnelS(double x)
    {
        CheckNotNaN(x, nameof(x));

        return Math.CopySign(FresnelCAndS(Math.Abs(x)).Imaginary, x);
    }

    /// <summary>
    /// The Fresnel integral $C(x)$: the area under $\cos(\tfrac{\pi}{2} t^2)$ for $t$ from 0 to $x$. $C(1) = 0.7799$,
    /// and $C(-x) = -C(x)$.
    /// </summary>
    /// <param name="x">It can be infinite. $C$ is $1 / 2$ at infinity.</param>
    /// <remarks>As accurate as <see cref="FresnelS"/>, and without the $\pi / 2$ in the same way.</remarks>
    public static double FresnelC(double x)
    {
        CheckNotNaN(x, nameof(x));

        return Math.CopySign(FresnelCAndS(Math.Abs(x)).Real, x);
    }

    /// <summary>C(x) + i * S(x), the area under exp(i * pi / 2 * t^2), for x of at least 0.</summary>
    private static Complex FresnelCAndS(double x)
    {
        if (x > 1e17) return new Complex(0.5, 0.5); // the wave that is left has a height of 1 / (pi * x)

        // exp(z) = 1 + z + z^2 / 2! + ..., and the area under t^(2k) is x^(2k + 1) / (2k + 1)
        var z = new Complex(0, Math.PI / 2 * x * x);
        if (x < FresnelTailStart)
        {
            var sum = Complex.Zero;
            var power = new Complex(x, 0);
            var term = power;
            for (var k = 1; sum + term != sum; k++)
            {
                sum += term;
                power *= z / k;
                term = power / (2 * k + 1);
            }

            return sum;
        }

        // the whole area is (1 + i) / 2. With u = -i * pi / 2 * t^2, the area beyond x is one under
        // exp(-u) * u^(1/2 - 1), as in the gamma function for a shape of 1/2
        // the angle can be a million half turns, so add what rounding x^2 has lost
        var square = x * x;
        var lost = Math.FusedMultiplyAdd(x, x, -square);
        var wave = Turn(square / 2) * Turn(lost / 2);
        return new Complex(0.5, 0.5) - x / 2 * wave * ExponentialIntegral.Fraction(-z, shape: 0.5);

        static Complex Turn(double halfTurns) => new(double.CosPi(halfTurns), double.SinPi(halfTurns));
    }

    /// <summary>Ci(x) + i * Si(x), for x of at least 0.</summary>
    private static Complex CiAndSi(double x)
    {
        if (double.IsPositiveInfinity(x)) return new Complex(0, Math.PI / 2);

        // exp(i * t) = cos(t) + i * sin(t), and Ei(i * x) is Ci(x) + i * (Si(x) + pi / 2)
        // log(i * x) = log(x) + i * pi / 2, so log(x) alone in the series of Ei leaves that out
        var z = new Complex(0, x);
        if (x < FractionStart)
            return ExponentialIntegral.EulersConstant + Math.Log(x) + ExponentialIntegral.Series(z);

        // from the other end: the whole area under sin(t) / t is pi / 2, and the area beyond x is E1(-z)
        var wave = new Complex(Math.Cos(x), Math.Sin(x));
        return new Complex(0, Math.PI / 2) - wave * ExponentialIntegral.Fraction(-z);
    }
}
