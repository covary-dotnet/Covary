using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The definite integral of a function, $\int_a^b f(x)\,dx$, estimated from its values at many points.
/// </summary>
public static class Integral
{
    // the relative error to aim for
    internal const double Accuracy = 1e-10;

    // halved at once, these are 20, enough for a smooth curve. Their points are at most about 1/90 of the range apart,
    // so few peaks are missed, and their edges at 0.05, 0.1, 0.15 and so on, where corners and jumps often are
    private const int FirstStrips = 10;

    // a wave that repeats 100 times needs about 4,000
    private const int MostStrips = 100_000;

    // how much of the area the rounding of x may decide
    private const double MostRounding = 0.01;

    /// <summary>
    /// Estimates $\int_a^bf(x)\,dx$, the area between $f$ and the $x$ axis, to about 10 digits, and more on a smooth
    /// curve. Area below the axis counts as negative. It can miss a narrow peak, and in an infinite range a wide one
    /// that is far out.
    /// </summary>
    /// <remarks>
    /// In a finite range, a spike narrower than about 1/90 of it can be missed. The answer is then the area without the
    /// spike, often exactly 0, without an error, so split the range there.
    /// <para>
    /// Far from 0 the answer is only as good as the doubles, which are $10^{-10}$ apart at 739000. A jump or steep
    /// slope there can put it off by about 2 of these gaps times its height. It throws if 1 gap could move it by 1%.
    /// </para>
    /// <para>
    /// An end can be infinite, if $f$ fades like $1 / x^{1.1}$ or faster, but waves that fade slowly throw, as
    /// $\cos(x) / (1 + x^2)$ does. And $f$ can be infinite at an end, as $1 / \sqrt{x}$ is at 0. If that end is not 0,
    /// as for $1 / \sqrt{1 - x}$, shift $x$ to put it there. The gaps between the first points are then up to a tenth
    /// of the distance to the nearest finite end, and more beyond 1000. If both ends are infinite, they are about 0.02
    /// near 0, and up to a tenth of $x$ further out. Split the range at a narrower peak.
    /// Once $f$ has faded, it counts as 0 where it is NaN or infinite further out. Work out the slow tail of a
    /// distribution directly, because $1 - F(x)$ rounds to 0 once $F(x)$ is within $10^{-16}$ of 1.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>Integral.Between(x => Integral.Between(y => x * y, 0, x), 0, 1)   // a double integral: 1/8</code>
    /// Give the edge of a region as limits. If $f$ jumps to 0 there instead, the answer can be wrong, or 0, without an
    /// error.
    /// </example>
    /// <exception cref="CalculationException">
    /// It does not converge, as for $1 / x$ from 1 to infinity, or 100,000 strips leave an error of over $10^{-10}$ of
    /// the area, counted without signs. Or $f$ is not finite at a point inside the range, or an end is infinite and $f$
    /// is 0 at every point tried, or the rounding of $x$ could move the area by 1% or more.
    /// </exception>
    public static double Between(Func<double, double> f, double from, double to)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckNotNaN(from, nameof(from));
        CheckNotNaN(to, nameof(to));

        if (from == to) return 0;
        if (double.IsInfinity(from) && double.IsFinite(to)) return -Between(f, to, from);

        return HasValueAt(f, from) && HasValueAt(f, to)
            ? AddUpStrips(f, from, to, FirstStrips, x => x, xIsExact: true).Area
            : OpenIntegral.Between(f, from, to);
    }

    private static bool HasValueAt(Func<double, double> f, double end) =>
        double.IsFinite(end) && double.IsFinite(f(end));

    /// <summary>
    /// The area, and its size if area below the axis counts as positive. xAt gives the x of a point, for an error.
    /// If x is worked out from another variable, it is not exact. Then f is a staircase from close up, and its steps
    /// could hide that it grows without limit.
    /// </summary>
    internal static (double Area, double Size) AddUpStrips(
        Func<double, double> f, double from, double to, int firstStrips, Func<double, double> xAt, bool xIsExact)
    {
        // in a narrower strip, points that should be apart may be the same double, and then its two estimates agree by
        // accident. So look there whether f grows without limit, or only jumps
        // measure the gaps between doubles at the end furthest from 0, where they are widest
        var narrowest = Rounding.ShortestStep(Math.Max(Math.Abs(from), Math.Abs(to)));

        // adaptive quadrature: estimate the area of each strip and its error, and halve the worst strips until the
        // total error is small. No strip is trusted before its halves were compared with it, so begin with halves
        // an inner integral can have a range of a few doubles, which is no reason to give up yet
        var strips = CutEvenly(f, from, to, firstStrips)
            .SelectMany(strip => strip.Halve(f))
            .ToList();
        var rounding = 0.0;

        while (true)
        {
            // relative to the sizes, because areas can cancel: sin(x) from 0 to 2 * pi has 2 and -2
            var size = strips.Sum(strip => Math.Abs(strip.Area));
            if (!double.IsFinite(size))
                throw new CalculationException($"f is too large to add up its area from {xAt(from)} to {xAt(to)}");

            var allowedError = Accuracy * size;
            if (strips.Sum(strip => strip.Error) <= allowedError)
            {
                if (rounding > MostRounding * size)
                    throw new CalculationException(
                        $"The rounding of x can move the area from {xAt(from)} to {xAt(to)} by 1% or more. Shift x " +
                        "to put the range near 0, where doubles are closest together");

                return (strips.Sum(strip => strip.Area), size);
            }

            if (strips.Count > MostStrips)
            {
                var thinnest = strips.MinBy(strip => Math.Abs(strip.Right - strip.Left));
                throw new CalculationException(
                    $"The integral did not converge after {strips.Count} strips, the narrowest near " +
                    $"{xAt(thinnest.Left)}, where f may grow without limit or change too often. Use a shorter range, " +
                    "or if f calculates in float, use double");
            }

            // if the errors add up to too much, at least one strip has more than an equal share of what is allowed
            // cutting from half a share leaves room for rounding in that sum
            var share = allowedError / strips.Count;
            strips = strips
                .SelectMany(strip => strip.Error <= share / 2 ? [strip] : Improve(strip, allowedError))
                .ToList();
        }

        Strip[] Improve(Strip strip, double allowedError)
        {
            // x is only known to the gap between two doubles. At 739000 that is 1e-10, and moving a jump from 1 to 3 by
            // that changes the area by 2e-10. A slope that climbs by 2 changes as much, so no strip can do better
            var gap = Rounding.GapAt(Math.Max(Math.Abs(strip.Left), Math.Abs(strip.Right)));
            var isSettled = xIsExact && strip.Error <= strip.Climb * gap;
            var isNarrow = Math.Abs(strip.Right - strip.Left) < narrowest;
            if (!isSettled && !isNarrow) return strip.Halve(f);

            var isPeak = !xIsExact || strip.IsPeakWithoutLimit(f, from, to, allowedError);
            if (isNarrow && isPeak)
                throw new CalculationException(
                    $"The integral does not converge near {xAt((strip.Left + strip.Right) / 2)}, where f may grow " +
                    "without limit. Split the range at that point");

            if (!isSettled || isPeak) return strip.Halve(f);

            rounding += strip.Climb * gap;
            return [strip with { Error = 0 }];
        }
    }

    private static List<Strip> CutEvenly(Func<double, double> f, double from, double to, int count)
    {
        // Lerp makes the last edge exactly the end. Past it f may have no value, as with root(1 - x) at 1
        double Edge(int i) => double.Lerp(from, to, i / (double)count);

        return Enumerable.Range(0, count).Select(i => Strip.Measure(f, Edge(i), Edge(i + 1))).ToList();
    }

    private readonly record struct Strip(
        double Left, double Right, double Area, double Error, double Lowest, double Highest)
    {
        public double Climb => Highest - Lowest;

        public static Strip Measure(Func<double, double> f, double left, double right)
        {
            var middle = (left + right) / 2;
            var halfWidth = (right - left) / 2;
            var (lowest, highest) = (double.PositiveInfinity, double.NegativeInfinity);
            double HeightAt(double x)
            {
                var height = f.FiniteValueAt(x);
                (lowest, highest) = (Math.Min(lowest, height), Math.Max(highest, height));
                return height;
            }

            double AtBoth(double x) => HeightAt(middle - x * halfWidth) + HeightAt(middle + x * halfWidth);

            var ends = HeightAt(left) + HeightAt(right);
            var outer = AtBoth(Math.Sqrt(2 / 3.0));
            var inner = AtBoth(Math.Sqrt(1 / 5.0));
            var center = HeightAt(middle);

            // Gauss chose the places of the points too, so that a few are exact for a polynomial of high degree. With
            // the ends among them (Gauss-Lobatto), 4 points are exact up to x^5. For x^2 from -1 to 1 they give
            // (1 + 5 * 1/5 + 5 * 1/5 + 1) / 6 = 2/3
            // Kronrod kept such points and added more in between, here 3, which makes all 7 exact up to x^9
            // the weights are from Gander and Gautschi, Adaptive quadrature - revisited (2000)
            var gauss = halfWidth * (1 / 6.0 * ends + 5 / 6.0 * inner);
            var kronrod = halfWidth
                * (11 / 210.0 * ends + 72 / 245.0 * outer + 125 / 294.0 * inner + 16 / 35.0 * center);

            // the true area is unknown, so take the distance between the two estimates as the error
            // on a smooth curve the 7 points are far closer than that, but not at a jump, so keep all of it, to be safe
            return new Strip(left, right, kronrod, Math.Abs(kronrod - gauss), lowest, highest);
        }

        /// <summary>Whether f seems to be infinite inside this narrow strip, and not only to jump.</summary>
        public bool IsPeakWithoutLimit(Func<double, double> f, double from, double to, double allowedError)
        {
            // come closer on each side, from 16 widths away to 1. Before a jump nothing changes, and the points inside
            // are as high as one side or the other. 1 / |x| climbs all the way, and far more on the last bit
            var width = Right - Left;
            double HeightAt(double x) => f.FiniteValueAt(Math.Clamp(x, Math.Min(from, to), Math.Max(from, to)));
            var (left, right) = (HeightAt(Left - width), HeightAt(Right + width));
            var before = Math.Max(
                Math.Abs(left - HeightAt(Left - 16 * width)), Math.Abs(right - HeightAt(Right + 16 * width)));
            var inside = Math.Max(Math.Min(left, right) - Lowest, Highest - Math.Max(left, right));

            // one of the 7 points is within 1/9 of a width of the peak, so for 1 / root|x| this is at least
            // (3 - 1) / (1 - 1/4) = 2.7 times. For log|x|, which has an area, it is about 1
            return inside > 1.5 * before && inside * Math.Abs(width) > allowedError;
        }

        public Strip[] Halve(Func<double, double> f)
        {
            var middle = (Left + Right) / 2;

            // for a corner 0.249 or 0.700 of the way from the middle to an edge, the two estimates agree, though both
            // are wrong. But then the halves do not add up to the whole, so count that difference as an error too
            var (left, right) = (Measure(f, Left, middle), Measure(f, middle, Right));
            var change = Math.Abs(left.Area + right.Area - Area);

            return
            [
                left with { Error = Math.Max(left.Error, change) },
                right with { Error = Math.Max(right.Error, change) }
            ];
        }
    }
}
