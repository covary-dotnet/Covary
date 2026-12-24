namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// The error function, $\mathrm{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$. It gives the probabilities of a
/// normal distribution: $\mathrm{erf}(k / \sqrt{2})$ is that of a value within $k$ standard deviations of the mean,
/// 0.683 for $k = 1$.
/// </summary>
public static class ErrorFunction
{
    // from here on the area is worked out from the far end. At 1.25, 1 - 0.92 = 0.08 has cost about 1 digit, and
    // closer to 0 the fraction in TailArea would need many more steps
    private const double TailStart = 1.25;

    // from here on, the smallest term of DawsonTail is below 1e-17
    private const double DawsonTailStart = 6.5;

    /// <summary>The error function $\mathrm{erf}(x)$, from -1 to 1. About 15 digits are right.</summary>
    public static double Erf(double x)
    {
        if (Math.Abs(x) < TailStart) return AreaFromZero(x);

        // the whole area above 0 is 1, and the curve is the same on both sides of 0
        return Math.CopySign(1 - TailArea(Math.Abs(x)), x);
    }

    /// <summary>
    /// The complementary error function $\mathrm{erfc}(x) = 1 - \mathrm{erf}(x)$, from 2 down to 0. It keeps the digits
    /// of a small answer, which <c>1 - Erf(x)</c> would lose. About 15 digits are right, for answers down to
    /// $10^{-300}$.
    /// </summary>
    public static double Erfc(double x)
    {
        if (Math.Abs(x) < TailStart) return 1 - AreaFromZero(x);

        return x < 0 ? 2 - TailArea(-x) : TailArea(x);
    }

    /// <summary>
    /// Dawson's integral, $D(x) = e^{-x^2} \int_0^xe^{t^2}\,dt$. It is close to $x$ near 0, highest at $x = 0.924$,
    /// where it is 0.541, and close to $1 / (2x)$ far out. About 15 digits are right.
    /// </summary>
    /// <remarks>
    /// The error function of an imaginary number is made of it:
    /// $\mathrm{erf}(ix) = \frac{2i}{\sqrt{\pi}} e^{x^2} D(x)$.
    /// </remarks>
    public static double Dawson(double x)
    {
        if (double.IsNaN(x)) return x;

        return Math.Abs(x) < DawsonTailStart ? ExpOfSquare(-1, x) * GrowingArea(x) : DawsonTail(x);
    }

    /// <summary>
    /// exp(factor * x^2), without the error of rounding x^2, for a factor such as -1 or -0.5, which rounds nothing.
    /// </summary>
    internal static double ExpOfSquare(double factor, double x)
    {
        // near 24^2 = 576, doubles are 1e-13 apart, so rounding x^2 costs up to 6e-14 of the answer
        // a fused multiply-add rounds only at its end, so x * x - square gives what the square has lost
        // then exp(square + lost) = exp(square) * exp(lost), and exp(lost) is 1 + lost for so small a number
        var square = x * x;
        var lost = Math.FusedMultiplyAdd(x, x, -square);
        var result = Math.Exp(factor * square);

        return result == 0 ? 0 : result * (1 + factor * lost); // lost is not finite for a huge x
    }

    /// <summary>The height of the curve at x. Its derivative is -2 * x * Height(x).</summary>
    private static double Height(double x) => 2 / Math.Sqrt(Math.PI) * ExpOfSquare(-1, x);

    /// <summary>The area under the curve from 0 to x. Negative when x is.</summary>
    private static double AreaFromZero(double x)
    {
        // area = height(x) * g(x), where g(x) = x + 2 * x^3 / 3 + 4 * x^5 / (3 * 5) + 8 * x^7 / (3 * 5 * 7) + ...
        // the first term of g has derivative 1, and each later one 2 * x * (the term before it), so g has derivative
        // 1 + 2 * x * g(x). By the product rule, the area then has derivative height(x)
        // that is what an area needs: moving x a little adds a strip as high as the curve
        // at x = 0.5, g = 0.5 + 0.0833 + 0.0083 + 0.0006 + ... = 0.5923, and the area is 0.8788 * 0.5923 = 0.5205
        var g = 0.0;
        var term = x;

        // stop when a term is too small to change the total
        for (var k = 3; g + term != g; k += 2)
        {
            g += term;
            term *= 2 * x * x / k;
        }

        return Height(x) * g;
    }

    /// <summary>The area under the curve beyond x, for x of at least TailStart.</summary>
    private static double TailArea(double x)
    {
        // from about 27 on, the height rounds to 0, and the area beyond x with it. The fraction would overflow at 1e154
        return Height(x) == 0 ? 0 : Height(x) * TailOverHeight(x);
    }

    /// <summary>
    /// Erfc(x) / Height(x), for x of at least 0. It falls like 1 / (2x), and so has a value where both round to 0.
    /// </summary>
    internal static double TailOverHeight(double x)
    {
        if (x < TailStart) return (1 - AreaFromZero(x)) / Height(x);

        // area = height(x) / (2x + 2 / (2x + 4 / (2x + 6 / (2x + ...)))), from integrating by parts again and again
        // taking two of these steps at a time needs half as many, and gives
        // area = height(x) * x / (2x^2 + 1 - 1 * 2 / (2x^2 + 5 - 3 * 4 / (2x^2 + 9 - 5 * 6 / (...))))
        // at x = 2, the area is 0.02067 * 2 / (9 - 0.163) = 0.004678
        var b0 = 2 * x * x + 1;

        return x / ContinuedFraction.Evaluate(b0, n => (-(2 * n - 1) * 2 * n, b0 + 4 * n));
    }

    /// <summary>The area under exp(t^2) for t from 0 to x.</summary>
    private static double GrowingArea(double x)
    {
        // exp(t^2) = 1 + t^2 + t^4 / 2! + t^6 / 3! + ..., so the area is x + x^3 / 3 + x^5 / (5 * 2!) + ...
        var sum = 0.0;
        var power = x;
        var term = x;
        for (var k = 1; sum + term != sum; k++)
        {
            sum += term;
            power *= x * x / k;
            term = power / (2 * k + 1);
        }

        return sum;
    }

    private static double DawsonTail(double x)
    {
        // integrating by parts gives 1 / (2x) * (1 + 1 / (2x^2) + 1 * 3 / (2x^2)^2 + 1 * 3 * 5 / (2x^2)^3 + ...)
        // the terms shrink until k = x^2 and then grow without end, so this works only if they get small enough first
        var sum = 0.0;
        var term = 0.5 / x;
        for (var k = 1; sum + term != sum; k++)
        {
            sum += term;
            term *= (2 * k - 1) / (2 * x * x);
        }

        return sum;
    }
}
