using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// Riemann's zeta function, $\zeta(s) = \sum_{n=1}^\infty 1 / n^s$ for $s$ above 1. Every whole number is a product of
/// primes in just one way, so it is also a product over the primes, $\prod_p 1 / (1 - p^{-s})$.
/// </summary>
public static class ZetaFunction
{
    // the first term that is left out is then below 2e-16
    private const int Terms = 15;

    /// <summary>
    /// $\zeta(s) = 1 + 1 / 2^s + 1 / 3^s + 1 / 4^s + \dots$ for $s$ above 1, such as $\zeta(2) = \pi^2 / 6$. Below 1
    /// that sum is infinite, and this is its analytic continuation: $\zeta(0) = -1 / 2$ and $\zeta(-1) = -1 / 12$.
    /// </summary>
    /// <param name="s">Any real number but 1, where zeta is infinite.</param>
    /// <remarks>
    /// About 14 digits are right, or 13 below $s = -50$. It is 0 at -2, -4, -6, ..., and between those it is infinite,
    /// or minus infinity, below about -262. The famous zeros are at complex numbers, which this does not take.
    /// </remarks>
    public static double Riemann(double s)
    {
        CheckFinite(s, nameof(s));
        if (s == 1) throw new ArgumentOutOfRangeException(nameof(s), s, "s must not be 1, where zeta is infinite");

        return s < -0.1 ? Reflected(s) : AddUp(s);
    }

    private static double AddUp(double s)
    {
        // 1 / 2^s is below the last digit of 1
        if (s > 60) return 1;

        var sum = 0.0;
        for (var n = Terms - 1; n >= 1; n--) sum += Math.Pow(n, -s);

        // from N = 15 on, take the area under 1 / x^s, which is N^(1 - s) / (s - 1), and half of the first term
        // Euler and Maclaurin found what is missing, from the derivatives at N. With N^-s taken out it is
        // s / (12 * N) - s * (s + 1) * (s + 2) / (720 * N^3) + ..., and the numbers are (2k)! / B(2k), for the
        // Bernoulli numbers B = 1/6, -1/30, 1/42, -1/30, 5/66
        // for s = 2 and N = 2 the parts are 1 + 1/2 + 1/8 + 1/48 - 1/960 = 1.6448, and pi^2 / 6 is 1.6449
        const double N = Terms;
        var r = 1 / (N * N);
        var correction = s / N * (1 / 12.0 - (s + 1) * (s + 2) * r * (1 / 720.0 - (s + 3) * (s + 4) * r
            * (1 / 30240.0 - (s + 5) * (s + 6) * r * (1 / 1209600.0 - (s + 7) * (s + 8) * r / 47900160))));

        return sum + Math.Pow(N, -s) * (N / (s - 1) + 0.5 + correction);
    }

    /// <summary>The same for an s below 0, from Riemann's formula between zeta(s) and zeta(1 - s).</summary>
    private static double Reflected(double s)
    {
        // zeta(s) = 2 * (2 * pi)^(s - 1) * sin(pi * s / 2) * gamma(1 - s) * zeta(1 - s)
        // for s = -1 that is 2 / (4 * pi^2) * (-1) * 1 * pi^2 / 6 = -1/12
        // 1 - s would be rounded, and at s = -255.6 that costs a digit. So use gamma(1 - s) = x * gamma(x) with x = -s,
        // and Stirling's formula, gamma(x) = root(2 * pi / x) * (x / e)^x * exp(correction)
        var x = -s;
        var sine = double.SinPi(s / 2);
        if (sine == 0) return 0;

        // the power in two halves, because it is too large for a double a little before zeta is
        var half = Math.Pow(x / (2 * Math.PI * Math.E), x / 2);
        var rest = Math.Sqrt(2 * x / Math.PI) * Math.Exp(GammaFunction.StirlingCorrection(x)) * AddUp(1 + x);
        return sine * half * rest * half;
    }
}
