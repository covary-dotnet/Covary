using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The Airy functions $\mathrm{Ai}$ and $\mathrm{Bi}$, two solutions of $y'' = xy$. They are waves for $x$ below 0.
/// Above 0, $\mathrm{Ai}$ fades and $\mathrm{Bi}$ grows. They describe the light near a rainbow, and a quantum particle
/// that runs up a slope.
/// </summary>
/// <remarks>
/// At least 13 digits are right for $x$ above -1, for answers down to $10^{-300}$. Below -1, where they are waves, the
/// error is at most about $10^{-14}$ of the height of the wave. Close to a zero, such as -2.3381 for Ai, that is a
/// larger share of the answer, which is nearly 0.
/// <para>
/// Where Ai is too small for a double, its log is $\tfrac{1}{2} \log(x / 3) - \log \pi + \log K_{1/3}(z)$, with
/// $z = \tfrac{2}{3} x^{3/2}$. The last term is <c>BesselFunction.LogK(1.0 / 3, z)</c>.
/// </para>
/// </remarks>
public static class AiryFunction
{
    // Ai(0) = 1 / (3^(2/3) * gamma(2/3)), and minus Ai'(0) = 1 / (3^(1/3) * gamma(1/3))
    private const double ValueAtZero = 0.35502805388781724;
    private const double FallAtZero = 0.25881940379280680;

    // further out than this, the terms of the series cancel in Ai, and below 0 in Bi too
    private const double SeriesEnd = 1;

    // further out, Angle keeps fewer than 14 decimal places
    private const double SmallestX = -1e12;

    /// <summary>
    /// The Airy function $\mathrm{Ai}(x)$. $\mathrm{Ai}(0) = 0.3550$, and it is 0 above about $x = 108$.
    /// </summary>
    /// <param name="x">At least $-10^{12}$.</param>
    public static double Ai(double x)
    {
        CheckX(x);
        if (x > SeriesEnd) return FadingAi(x).Value;
        if (x < -SeriesEnd) return Waves(x).Values.Real;

        var (f, g) = Series(x);
        return ValueAtZero * f.Value - FallAtZero * g.Value;
    }

    /// <summary>
    /// The Airy function $\mathrm{Bi}(x)$. $\mathrm{Bi}(0) = 0.6149$, and it is infinity above about $x = 104$.
    /// </summary>
    /// <param name="x">At least $-10^{12}$.</param>
    public static double Bi(double x)
    {
        CheckX(x);
        if (x < -SeriesEnd) return -Waves(x).Values.Imaginary;

        var (f, g) = Series(x);
        return Math.Sqrt(3) * (ValueAtZero * f.Value + FallAtZero * g.Value);
    }

    /// <summary>The derivative of <see cref="Ai"/>. $\mathrm{Ai}'(0) = -0.2588$.</summary>
    /// <param name="x">At least $-10^{12}$.</param>
    public static double AiDerivative(double x)
    {
        CheckX(x);
        if (x > SeriesEnd) return FadingAi(x).Derivative;
        if (x < -SeriesEnd) return Waves(x).Derivatives.Real;

        var (f, g) = Series(x);
        return ValueAtZero * f.Derivative - FallAtZero * g.Derivative;
    }

    /// <summary>
    /// The derivative of <see cref="Bi"/>. $\mathrm{Bi}'(0) = 0.4483$, and it is infinity above about $x = 104$.
    /// </summary>
    /// <param name="x">At least $-10^{12}$.</param>
    public static double BiDerivative(double x)
    {
        CheckX(x);
        if (x < -SeriesEnd) return -Waves(x).Derivatives.Imaginary;

        var (f, g) = Series(x);
        return Math.Sqrt(3) * (ValueAtZero * f.Derivative + FallAtZero * g.Derivative);
    }

    /// <summary>
    /// The solutions of y'' = x * y that start at 0 with the value 1 and slope 0, and with the value 0 and slope 1.
    /// </summary>
    private static ((double Value, double Derivative) F, (double Value, double Derivative) G) Series(double x)
    {
        // y'' = x * y turns c * x^n into c * x^(n + 3) / ((n + 2) * (n + 3)), and so
        // f = 1 + x^3 / (2 * 3) + x^6 / (2 * 3 * 5 * 6) + ...
        // g = x + x^4 / (3 * 4) + x^7 / (3 * 4 * 6 * 7) + ...
        // at x = 1, f = 1.1723 and g = 1.0853, so Ai(1) = 0.3550 * 1.1723 - 0.2588 * 1.0853 = 0.1353
        return (Sum(first: 1, power: 0), Sum(first: x, power: 1));

        (double Value, double Derivative) Sum(double first, int power)
        {
            var (value, derivative) = (0.0, (double)power);
            var term = first;

            // stop when a term is too small to change the total
            for (var n = power; value + term != value; n += 3)
            {
                value += term;

                // the derivative of c * x^(n + 3) is c * (n + 3) * x^(n + 2)
                derivative += term * (x * x / (n + 2));
                term *= x * x / (n + 2) * x / (n + 3);
            }

            return (value, derivative);
        }
    }

    /// <summary>Ai and its derivative for an x above 0, where they fade.</summary>
    private static (double Value, double Derivative) FadingAi(double x)
    {
        // Ai is 1 / pi times the area under cos(t^3 / 3 + x * t) for t from 0 to infinity, which never fades
        // that is half the area under exp(i * (t^3 / 3 + x * t)), and moving the path up to t + i * root(x) gives
        // exp(-2/3 * x^(3/2)) times that under exp(-root(x) * t^2) * cos(t^3 / 3), which does
        var root = Math.Sqrt(x);
        var step = BesselFunction.TrapeziumStep(2 * root);
        var (area, slope) = (0.5, -0.5 * root);
        double fade;
        var k = 1;
        do
        {
            var t = k * step;
            var (sin, cos) = Math.SinCos(t * t * t / 3);
            fade = Math.Exp(-root * t * t);
            area += fade * cos;

            // a derivative by x puts i * (t + i * root(x)) in front, and its real part is left
            slope -= fade * (root * cos + t * sin);
            k++;
        } while (fade > 1e-18);

        var (angle, lost) = Angle(x);
        var height = Math.Exp(-angle);
        if (height == 0) return (0, 0);

        height *= (1 - lost) * step / Math.PI;
        return (height * area, height * slope);
    }

    /// <summary>Ai - i * Bi and its derivative, for an x below 0.</summary>
    private static (Complex Values, Complex Derivatives) Waves(double x)
    {
        // with H = J + i * Y at the angle z = 2/3 * |x|^(3/2)
        // Ai - i * Bi = root(|x| / 3) * exp(i * pi / 6) * H(1/3, z), and its derivative
        // Ai' - i * Bi' = |x| / root(3) * exp(-i * pi / 6) * H(2/3, z)
        var (angle, lost) = Angle(-x);
        var turn = new Complex(Math.Sqrt(3) / 2, 0.5);
        var rest = new Complex(Math.Cos(lost), Math.Sin(lost)); // H turns by about the angle

        var values = Math.Sqrt(-x / 3) * turn * rest * BesselFunction.Hankel(1 / 3.0, angle).Value;
        var derivatives = -x / Math.Sqrt(3) * Complex.Conjugate(turn) * rest
            * BesselFunction.Hankel(2 / 3.0, angle).Value;
        return (values, derivatives);
    }

    /// <summary>2/3 * x^(3/2), and what is lost by rounding it.</summary>
    private static (double Angle, double Lost) Angle(double x)
    {
        // at x = 100 the angle is 667, where doubles are 1e-13 apart, and exp(-angle) would be wrong by that share
        // a fused multiply-add rounds only at its end, so it finds what each step has lost
        var root = Math.Sqrt(x);
        var rootLost = Math.FusedMultiplyAdd(-root, root, x) / (2 * root);
        var product = x * root;
        var productLost = Math.FusedMultiplyAdd(x, root, -product) + x * rootLost;
        var angle = 2 * product / 3;

        return (angle, (Math.FusedMultiplyAdd(-3, angle, 2 * product) + 2 * productLost) / 3);
    }

    private static void CheckX(double x)
    {
        CheckFinite(x, nameof(x));
        if (x < SmallestX) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be at least -1e12");
    }
}
