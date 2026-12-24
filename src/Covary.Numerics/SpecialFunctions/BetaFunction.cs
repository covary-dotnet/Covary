using static Covary.Numerics.SpecialFunctions.GammaFunction;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The beta function, $B(a, b) = \int_0^1 t^{a-1} (1 - t)^{b-1}\,dt$. It is $\Gamma(a)\,\Gamma(b) / \Gamma(a + b)$.
/// </summary>
public static class BetaFunction
{
    // near the mean, two parameters this large take 0.1 to 0.3 s, and longer for every step up. A probability there has
    // only 5 digits left
    private const double LargestParameter = 1e20;

    /// <summary>
    /// The regularised incomplete beta function $I_x(a, b)$: the share of the area under $t^{a-1} (1 - t)^{b-1}$ that
    /// lies below $x$. It is the cumulative distribution function of a beta distribution.
    /// </summary>
    /// <param name="a">Above 0.</param>
    /// <param name="b">Above 0.</param>
    /// <param name="x">From 0 to 1.</param>
    /// <remarks>
    /// About 12 digits are right, for answers down to $10^{-290}$, and 11 for parameters of a million. For larger ones
    /// the rounding of $x$ costs more, and leaves 9 digits at $10^{12}$ and 7 at $10^{16}$. For a parameter below 0.1 a
    /// small answer is only right to about 13 decimal places.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Both parameters are above a million, and one is above $10^{20}$.
    /// </exception>
    public static double Regularized(double a, double b, double x)
    {
        CheckPositive(a, nameof(a));
        CheckPositive(b, nameof(b));
        if (x < 0 || x > 1) throw new ArgumentOutOfRangeException(nameof(x), x, "x must be from 0 to 1");

        return Regularized(a, b, x, 1 - x);
    }

    /// <summary>The same, for a caller who has 1 - x to more digits than x can give.</summary>
    internal static double Regularized(double a, double b, double x, double oneMinusX)
    {
        if (x == 0) return 0;
        if (oneMinusX == 0) return 1;
        if (Math.Min(a, b) > 1e6 && Math.Max(a, b) > LargestParameter)
            throw new CalculationException(
                $"The parameters {a} and {b} are too large. With both above a million, neither can be above 1e20");

        // with two tiny parameters, or a single one so tiny that 1 / a can be infinite, all of the area is at the two
        // ends. The shares go as 1 / a and 1 / b, which puts b / (a + b) of it at 0
        if (Math.Max(a, b) < 1e-16 || Math.Min(a, b) < 1e-300) return b / (a + b);

        // the fraction needs an x that is not far above the mean, a / (a + b), to stay above 0 and to converge quickly
        // seen from the other end, x swaps with 1 - x and a with b, and the share below becomes the share above
        // this is x < (a + 1) / (a + b + 2), but close to 1 that can round to x, and then the fraction would start at 0
        return x * (b + 1) < (a + 1) * oneMinusX
            ? AreaBelow(a, b, x, oneMinusX)
            : 1 - AreaBelow(b, a, oneMinusX, x);
    }

    /// <summary>The log of x * (1 - x) * density, which is x^a * (1 - x)^b divided by the beta function.</summary>
    internal static double LogDensityTimesBothSides(double a, double b, double x, double oneMinusX)
    {
        // as in GammaFunction.LogDensityTimesX, put Stirling's formula in for each of the three gammas
        // the powers of x and 1 - x go with those of a and b, and leave one Deviance for each side
        // each compares a parameter with what x would predict for it: a with (a + b) * x, and b with (a + b) * (1 - x)
        var n = a + b;
        var correction = StirlingCorrection(a) + StirlingCorrection(b) - StirlingCorrection(n);

        return 0.5 * Math.Log(a * b / (2 * Math.PI * n)) - Deviance(a, n * x) - Deviance(b, n * oneMinusX) - correction;
    }

    private static double AreaBelow(double a, double b, double x, double oneMinusX)
    {
        // share = x * (1 - x) * density / (b0 + a1 / (b1 + a2 / (b2 + ...))), from DiDonato and Morris (1992)
        // the two numbers for each n below are a_n and b_n
        // for b = 1, b0 is a * (1 - x) and a1 is 0, which leaves x^a
        var height = Math.Exp(LogDensityTimesBothSides(a, b, x, oneMinusX));
        if (height == 0) return 0; // the fraction can overflow there

        var aboveMean = b * x - a * oneMinusX;
        // where Regularized changes ends, 1 - aboveMean can round to 0. The fraction divides by b0, so keep it above 0
        var b0 = a * Math.Max(1 - aboveMean, 1e-30) / (a + 1);
        var fraction = ContinuedFraction.Evaluate(b0, n =>
        {
            var s = n * (b - n) * x / (a + 2 * n - 1);

            // n - 1 comes first, because a + 1 - 1 would lose the digits of a small a
            return (
                s * (a + (n - 1)) * (a + b + (n - 1)) * x / (a + 2 * n - 1),
                s + n + (a + n) * (1 - aboveMean + n * (1 + oneMinusX)) / (a + 2 * n + 1));
        });

        // rounding can bring a share of nearly 1 just above it
        return Math.Min(height / fraction, 1);
    }
}
