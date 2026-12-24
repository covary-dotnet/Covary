using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The elliptic functions sn, cn and dn of Jacobi. They undo the integral $F$ of <see cref="EllipticIntegral"/>: if
/// $u = F(\varphi, m)$, then $\mathrm{sn}\,u = \sin \varphi$, $\mathrm{cn}\,u = \cos \varphi$ and
/// $\mathrm{dn}\,u = \sqrt{1 - m \sin^2 \varphi}$. They tell where a pendulum is at any time, however far it swings.
/// </summary>
/// <example>
/// <code>
/// // a pendulum of 1 m, let go at 90 degrees: m = sin(45 degrees)^2 = 0.5. After 0.5 s it is at 0.4018, or 23 degrees
/// var (_, cn, dn) = EllipticFunction.Jacobi(u: 0.5 * Math.Sqrt(9.81 / 1), squaredModulus: 0.5);
/// var angle = 2 * Math.Asin(Math.Sqrt(0.5) * cn / dn);
/// </code>
/// </example>
public static class EllipticFunction
{
    /// <summary>
    /// The three functions at $u$. For $m = 0$ they are $\sin(u)$, $\cos(u)$ and 1, and for $m = 1$ they are $\tanh(u)$
    /// and, for both cn and dn, $1 / \cosh(u)$. For every $m$ below 1, sn and cn are waves that repeat after $4 K(m)$.
    /// </summary>
    /// <param name="u">
    /// In radians for $m = 0$. A pendulum of length $l$ has $u = t \sqrt{g / l}$ after a time $t$.
    /// </param>
    /// <param name="squaredModulus">$m = k^2$, and not $k$. At most 1. It can be negative.</param>
    /// <remarks>
    /// For a $u$ of a few periods, about 14 decimal places of sn and cn are right, and 13 digits of dn, which can be as
    /// large as $\sqrt{1 - m}$. After that the error grows with $u$, as for a sine. For $m$ above 1, use
    /// $\mathrm{sn}(u, m) = \mathrm{sn}(ku, 1 / m) / k$, $\mathrm{cn}(u, m) = \mathrm{dn}(ku, 1 / m)$ and
    /// $\mathrm{dn}(u, m) = \mathrm{cn}(ku, 1 / m)$.
    /// </remarks>
    public static (double Sn, double Cn, double Dn) Jacobi(double u, double squaredModulus)
    {
        CheckFinite(u, nameof(u));
        EllipticIntegral.CheckSquaredModulus(squaredModulus);
        if (squaredModulus == 1) return (Math.Tanh(u), 1 / Math.Cosh(u), 1 / Math.Cosh(u));

        return ByLanden(u, Math.Sqrt(1 - squaredModulus));
    }

    /// <summary>The three functions for m = 1 - p^2, where p is above 0.</summary>
    private static (double Sn, double Cn, double Dn) ByLanden(double u, double p)
    {
        // at p = 1, m is 0
        if (Math.Abs(1 - p) < 1e-15) return (Math.Sin(u), Math.Cos(u), 1);

        // Landen's transformation gives the functions for p at u from those for root(p) / mean at u * mean, with
        // mean = (1 + p) / 2. These are the two means of 1 and p, as in the arithmetic-geometric mean, and they are far
        // closer together
        // from p = 0.1 it goes to 0.575, 0.963, 0.9998 and soon to 1
        var mean = (1 + p) / 2;
        var (s, c, d) = ByLanden(u * mean, Math.Sqrt(p) / mean);

        // every sum adds parts of at least 0, so nothing cancels
        var bottom = 1 + s * s + p * c * c;
        return (2 * s / bottom, 2 * mean * c * d / bottom, (p * (1 + s * s) + c * c) / bottom);
    }
}
