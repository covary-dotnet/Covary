using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The Legendre, Chebyshev, Hermite and Laguerre polynomials. In each family, two of different degrees are orthogonal:
/// $\int p_m(x)\,p_n(x)\,w(x)\,dx = 0$, with a weight $w$. Where one is too large for a double, it is plus or minus
/// infinity.
/// </summary>
/// <remarks>
/// To fit a polynomial of a high degree, scale $x$ to between -1 and 1, and use Qr with a row $[T_0(x), T_1(x), \dots]$
/// of Chebyshev polynomials for each point, in place of $[1, x, x^2, \dots]$. High powers are too alike, and Qr throws
/// from about degree 40. Have several points for each degree.
/// <para>
/// There are no lists of coefficients, because they grow and cancel: with those of $P_{40}$, the Legendre polynomial of
/// degree 40, <see cref="Algebra.Polynomial"/> has only 2 right digits near 1.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var rows = Matrix&lt;double&gt;.Create(x.Length, 31, (i, n) => OrthogonalPolynomial.Chebyshev(n, x[i]));
/// </code>
/// </example>
public static class OrthogonalPolynomial
{
    /// <summary>
    /// The Legendre polynomial $P_n(x)$, such as $P_2(x) = (3x^2 - 1) / 2$. The weight is 1, from -1 to 1, and $P_n(1)$
    /// is 1.
    /// </summary>
    /// <remarks>
    /// From -1 to 1 the error is at most about $10^{-16} n^2$, for a degree $n$. It is largest close to the ends, where
    /// rounding $x$ changes the answer by about as much. Beyond the ends, the relative error is at most about that.
    /// </remarks>
    public static double Legendre(int degree, double x) =>
        StepUpTo(degree, x, (n, p, before) => ((2 * n + 1) * x * p - n * before) / (n + 1));

    /// <summary>
    /// The Chebyshev polynomial of the first kind $T_n(x)$, such as $T_2(x) = 2x^2 - 1$. The weight is
    /// $1 / \sqrt{1 - x^2}$, from -1 to 1, and $T_n(\cos t)$ is $\cos(nt)$.
    /// </summary>
    /// <remarks>As accurate as <see cref="Legendre"/>.</remarks>
    public static double Chebyshev(int degree, double x) =>
        StepUpTo(degree, x, (_, t, before) => 2 * x * t - before);

    /// <summary>
    /// The physicists' Hermite polynomial $H_n(x)$, such as $H_2(x) = 4x^2 - 2$. The weight is $e^{-x^2}$, for every
    /// $x$.
    /// </summary>
    /// <remarks>
    /// The probabilists' $\mathit{He}_n(x)$, such as $\mathit{He}_2(x) = x^2 - 1$, has the weight $e^{-x^2 / 2}$, and
    /// is $2^{-n / 2} H_n(x / \sqrt{2})$. About 14 digits are right, of $\sqrt{2^nn!} e^{x^2 / 2}$, which is about the
    /// largest that $H_n$ is near $x$. From about degree 270, most values are too large for a double.
    /// </remarks>
    public static double Hermite(int degree, double x) =>
        StepUpTo(degree, x, (n, h, before) => 2 * x * h - 2 * n * before);

    /// <summary>
    /// The Laguerre polynomial $L_n(x)$, such as $L_2(x) = (x^2 - 4x + 2) / 2$. The weight is $e^{-x}$, from 0 up, and
    /// $L_n(0)$ is 1. Some books leave out the division by $n!$, and have $x^2 - 4x + 2$.
    /// </summary>
    /// <remarks>
    /// From 0 up, the error is at most about $10^{-16} n^2$ of $e^{x / 2}$, and $L_n$ is never larger than $e^{x / 2}$.
    /// Below 0, the relative error is at most about $10^{-16} n^2$.
    /// </remarks>
    public static double Laguerre(int degree, double x) =>
        StepUpTo(degree, x, (n, l, before) => ((2 * n + 1 - x) * l - n * before) / (n + 1));

    /// <summary>Climbs from degree 0. next gives p_(n+1) from n, p_n and p_(n-1).</summary>
    private static double StepUpTo(int degree, double x, Func<int, double, double, double> next)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(degree);
        CheckFinite(x, nameof(x));

        // x * p_n has degree n + 1, so it is a mix of p_0 to p_(n+1). The share of p_k comes from the integral of
        // p_n * (x * p_k) * weight. For k below n - 1 that is 0: x * p_k has a degree below n, and p_n is orthogonal
        // to every polynomial of a lower degree
        // only three terms are left, x * p_n = a * p_(n+1) + b * p_n + c * p_(n-1), and this gives p_(n+1)
        // at n = 0, all but Chebyshev multiply the value before by 0. T_(-1) = cos(-t) = cos(t) = x
        var (before, value) = (x, 1.0);
        var exponent = 0;
        for (var n = 0; n < degree; n++)
        {
            (before, value) = (value, next(n, value, before));

            // infinity - infinity would be NaN, so keep the size apart, as a power of 2. That does not round
            if (Math.Abs(value) > 1e8)
            {
                var size = Math.ILogB(value);
                (before, value) = (Math.ScaleB(before, -size), Math.ScaleB(value, -size));
                exponent += size;
            }
        }

        // -0 + 0 is 0, so P_3(0) does not print as "-0"
        return Math.ScaleB(value, exponent) + 0;
    }
}
