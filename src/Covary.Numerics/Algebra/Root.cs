using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Algebra;

/// <summary>
/// Finds a root of a function, an $x$ where $f(x) = 0$: between two points by bisection, or for several equations at
/// once by Newton's method.
/// </summary>
public static partial class Root
{
    // a larger share than this of the largest value is a jump. Even the cube root of x - 1, which is vertical at its
    // root, is below 1e-5 one double away from it
    private const double LargestLeftover = 1e-3;

    /// <summary>
    /// Finds an $x$ between from and to where $f$ crosses 0, as closely as a double and the rounding inside $f$ allow.
    /// $f$ must be above 0 at one end and below 0 at the other. If it crosses 0 several times, this finds one of them.
    /// </summary>
    /// <remarks>
    /// A jump over 0 counts as a root if, on both sides, $|f|$ is at most 1/1000 of the largest that it meets, as
    /// beside a very steep root. The largest is usually at an end, so a wide range hides a larger jump: where $f$ goes
    /// up to 1,000,000, one from -900 to 900 is not seen. If $f$ can jump, choose a narrow range, and check $f$ at the
    /// answer.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// $f$ is not finite at a point it uses, or jumps over 0, as $\tan(x)$ does at $\pi / 2$.
    /// </exception>
    public static double Between(Func<double, double> f, double from, double to)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckFinite(from, nameof(from));
        CheckFinite(to, nameof(to));

        var largest = 0.0;
        double HeightAt(double x)
        {
            var height = f.FiniteValueAt(x);
            largest = Math.Max(largest, Math.Abs(height));
            return height;
        }

        var start = new Point(from, HeightAt(from));
        var end = new Point(to, HeightAt(to));

        if (start.Height == 0) return from;
        if (end.Height == 0) return to;
        if (start.Height < 0 == end.Height < 0)
            throw new ArgumentException(
                $"f must be above 0 at one end and below 0 at the other, but f({from}) is {start.Height} and " +
                $"f({to}) is {end.Height}. There may be no root between them, or an even number", nameof(f));

        var (closest, other) = Narrow(HeightAt, start, end);

        // at a root both points are now close to 0, and at a jump at least one is not
        if (Math.Abs(other.Height) > LargestLeftover * largest)
            throw new CalculationException(
                $"f jumps over 0 near {closest.X}, from {closest.Height} to {other.Height}");

        return closest.X;
    }

    /// <summary>
    /// Narrows a change of sign down to two neighbouring doubles, or to one point twice if f is exactly 0 there.
    /// It does not check for a jump over 0.
    /// </summary>
    internal static (Point Closest, Point Other) Narrow(Func<double, double> f, Point start, Point end)
    {
        // bisection: keep halving the gap, always with one point below 0 and one above
        // a curve without a jump has to cross 0 between the two. Each halving gains a binary digit
        var (below, above) = start.Height < 0 ? (start, end) : (end, start);

        while (true)
        {
            var x = (below.X + above.X) / 2;
            if (x == below.X || x == above.X) break;

            var middle = new Point(x, f(x));
            if (middle.Height == 0) return (middle, middle);

            if (middle.Height < 0) below = middle;
            else above = middle;
        }

        return -below.Height < above.Height ? (below, above) : (above, below);
    }

    internal readonly record struct Point(double X, double Height);
}
