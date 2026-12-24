using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The elliptic integrals of Legendre: $F(\varphi, m) = \int_0^\varphi d\theta / \sqrt{1 - m \sin^2 \theta}$, $E$ with
/// the root on top instead, and $K(m) = F(\pi / 2, m)$. They take the square of the modulus, $m = k^2$, and not $k$:
/// many books write $K(k)$, and $K(0.5)$ here is their $K(0.7071)$. $E$ gives the length of an ellipse, and $K$ the
/// period of a pendulum.
/// </summary>
/// <example>
/// <code>
/// // half-axes 2 and 1: m = 1 - (1 / 2)^2 = 0.75, and once round is 9.6884
/// var length = 4 * 2 * EllipticIntegral.E(squaredModulus: 0.75);
///
/// // a pendulum of 1 m, let go at 90 degrees: m = sin(45 degrees)^2 = 0.5, and it takes 2.3678 s to come back
/// var period = 4 * Math.Sqrt(1 / 9.81) * EllipticIntegral.K(squaredModulus: 0.5);
/// </code>
/// </example>
public static class EllipticIntegral
{
    /// <summary>
    /// The complete elliptic integral of the first kind: the area under $1 / \sqrt{1 - m \sin^2 t}$ for $t$ from 0 to
    /// $\pi / 2$, where $m = k^2$ is the squared modulus. $K(0) = \pi / 2$, and $K(0.5) = 1.8541$.
    /// </summary>
    /// <param name="squaredModulus">$m = k^2$, and not $k$. Below 1, where $K$ is infinite. It can be negative.</param>
    /// <remarks>
    /// About 15 digits are right. If $m$ is so close to 1 that a double loses the digits of $p = 1 - m$, start from
    /// $p$: $K(1 - p) = K(1 - 1 / p) / \sqrt{p}$. For a pendulum let go at an angle $a$, $p$ is $\cos^2(a / 2)$.
    /// </remarks>
    public static double K(double squaredModulus)
    {
        CheckSquaredModulus(squaredModulus);
        if (squaredModulus == 1)
            throw new ArgumentOutOfRangeException(
                nameof(squaredModulus), squaredModulus, "squaredModulus must be below 1, because K(1) is infinite");

        return FirstAndSecond(sine: 1, cosine: 0, squaredModulus).First;
    }

    /// <summary>
    /// The complete elliptic integral of the second kind: the area under $\sqrt{1 - m \sin^2 t}$ for $t$ from 0 to
    /// $\pi / 2$, where $m = k^2$ is the squared modulus. $E(0) = \pi / 2$, $E(0.75) = 1.2111$, and $E(1) = 1$.
    /// </summary>
    /// <param name="squaredModulus">$m = k^2$, and not $k$. At most 1. It can be negative.</param>
    /// <remarks>
    /// About 14 digits are right. An ellipse with the half-axes $a$ and $b$ is $4 aE(1 - (b / a)^2)$ long, whichever of
    /// the two is longer.
    /// </remarks>
    public static double E(double squaredModulus)
    {
        CheckSquaredModulus(squaredModulus);
        if (squaredModulus == 1) return 1;

        return FirstAndSecond(sine: 1, cosine: 0, squaredModulus).Second;
    }

    /// <summary>
    /// The incomplete elliptic integral of the first kind: the area for <see cref="K"/>, but for $t$ from 0 to an
    /// angle. $F(1, 0.5) = 1.0832$.
    /// </summary>
    /// <param name="angle">In radians. Each further $\pi$ adds $2 K$.</param>
    /// <param name="squaredModulus">
    /// $m = k^2$, and not $k$. At most 1. For 1, the angle must be between $-\pi / 2$ and $\pi / 2$.
    /// </param>
    /// <remarks>About 15 digits are right.</remarks>
    public static double F(double angle, double squaredModulus)
    {
        CheckFinite(angle, nameof(angle));
        CheckSquaredModulus(squaredModulus);
        if (squaredModulus == 1 && Math.Abs(angle) >= Math.PI / 2)
            throw new ArgumentOutOfRangeException(
                nameof(angle), angle, "For a squaredModulus of 1, F is infinite from an angle of pi / 2 on");

        var (halfTurns, sine, cosine) = SplitAngle(angle);
        var part = FirstAndSecond(sine, cosine, squaredModulus).First;

        return halfTurns == 0 ? part : 2 * halfTurns * K(squaredModulus) + part;
    }

    /// <summary>
    /// The incomplete elliptic integral of the second kind: the area for the other $E$, but for $t$ from 0 to an angle.
    /// $E(1, 0.5) = 0.9273$.
    /// </summary>
    /// <param name="angle">In radians. Each further $\pi$ adds $2 E$.</param>
    /// <param name="squaredModulus">$m = k^2$, and not $k$. At most 1. It can be negative.</param>
    /// <remarks>
    /// About 14 digits are right. For $m$ close to 1, the error can be $4 \times 10^{-14}$ of the answer.
    /// </remarks>
    public static double E(double angle, double squaredModulus)
    {
        CheckFinite(angle, nameof(angle));
        CheckSquaredModulus(squaredModulus);

        var (halfTurns, sine, cosine) = SplitAngle(angle);
        var part = FirstAndSecond(sine, cosine, squaredModulus).Second;

        return 2 * halfTurns * E(squaredModulus) + part;
    }

    /// <summary>The integrals F and E up to an angle, given by its sine and its cosine, which is at least 0.</summary>
    private static (double First, double Second) FirstAndSecond(double sine, double cosine, double m)
    {
        // with s = sine and c = cosine, put u = s^2 / sin(t)^2 - 1. Then F is s / 2 times the area under
        // 1 / root((u + x) * (u + y) * (u + z)) for u above 0, with x = c^2, y = 1 - m * s^2 and z = 1
        // if all three were a, the area would be 2 / root(a), and Carlson (1979) brings them together:
        // the area stays the same if each of them becomes (itself + shift) / 4, with the shift below
        var s2 = sine * sine;
        var x = cosine * cosine;
        var y = x + (1 - m) * s2; // 1 - m * s^2 would lose digits where it is close to 0
        var z = 1.0;

        // E = F - m * D, where D is the area under sin(t)^2 / root(1 - m * sin(t)^2)
        // that is s^3 / 2 times the area with another u + z below the line, which shrinks to 1/4 in each step and
        // leaves 2 / (root(z) * (z + shift)) behind
        var d = 0.0;
        var weight = 1.0;
        double mean;
        while (true)
        {
            // the differences from the mean add up to 0, so only their squares are left as an error in F
            // the last part of D counts z three times, and its larger error is made small by weight
            mean = (x + y + z) / 3;
            if (Math.Max(Math.Max(x, y), z) - Math.Min(Math.Min(x, y), z) < 1e-8 * mean) break;

            var (rootX, rootY, rootZ) = (Math.Sqrt(x), Math.Sqrt(y), Math.Sqrt(z));
            var shift = rootX * rootY + rootY * rootZ + rootZ * rootX;
            d += weight / (rootZ * (z + shift));
            weight /= 4;
            (x, y, z) = ((x + shift) / 4, (y + shift) / 4, (z + shift) / 4);
        }

        d += weight / (3 * mean * Math.Sqrt(mean));

        var first = sine / Math.Sqrt(mean);
        return (first, first - m * s2 * sine * d);
    }

    /// <summary>
    /// Takes whole half turns from an angle, and gives the sine and the cosine of what remains, from -pi / 2 to pi / 2.
    /// </summary>
    private static (double HalfTurns, double Sine, double Cosine) SplitAngle(double angle)
    {
        // Math.PI is 1.2e-16 short of pi, and taking it away would move an angle near pi / 2, where F can be steep
        // Math.Sin, Math.Cos and Math.Tan work with pi itself. The tangent is the same after a half turn
        var tangent = Math.Tan(angle);
        var halfTurns = Math.Round((angle - Math.Atan(tangent)) / Math.PI);

        return (halfTurns, Math.CopySign(Math.Sin(angle), tangent), Math.Abs(Math.Cos(angle)));
    }

    internal static void CheckSquaredModulus(double squaredModulus)
    {
        if (!double.IsFinite(squaredModulus) || squaredModulus > 1)
            throw new ArgumentOutOfRangeException(
                nameof(squaredModulus), squaredModulus, "squaredModulus, which is k^2, must be finite and at most 1");
    }
}
