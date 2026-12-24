using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between points with a smooth curve. Each gap between two points has a cubic of its own,
/// $a + bx + cx^2 + dx^3$, and they join without a jump in value, first derivative or second derivative.
/// </summary>
/// <remarks>
/// The curve goes through every point, so it also follows any noise, and it can overshoot where the points jump, which
/// a <see cref="MonotoneSpline"/> never does. <see cref="Through"/> suits most data, and <see cref="Natural"/> and
/// <see cref="Clamped"/> are for when something is known about the two ends. For a surface, use
/// <see cref="BicubicSpline"/>.
/// </remarks>
public sealed class CubicSpline
{
    private readonly double[] _x;
    private readonly double[] _y;

    // one for each point. In between, the second derivative of a cubic follows a straight line
    private readonly double[] _secondDerivatives;

    internal CubicSpline(double[] x, double[] y, double[] secondDerivatives)
    {
        _x = x;
        _y = y;
        _secondDerivatives = secondDerivatives;
    }

    /// <summary>The second derivative of the curve at each point.</summary>
    internal ReadOnlySpan<double> SecondDerivatives => _secondDerivatives;

    /// <summary>
    /// Finds the curve through $(x_0, y_0)$, $(x_1, y_1)$ and so on. Needs increasing $x$. Two points give a straight
    /// line, three a parabola and four a single cubic.
    /// </summary>
    /// <remarks>
    /// The ends use the not-a-knot condition: the first two pieces are one cubic, and so are the last two.
    /// </remarks>
    public static CubicSpline Through(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPoints(x, y);

        return new CubicSpline(x.ToArray(), y.ToArray(), NotAKnot(x, y));
    }

    /// <summary>The natural spline, which straightens out at both ends: the second derivative is 0 there.</summary>
    /// <remarks>Few functions are straight at their ends, so <see cref="Through"/> is usually closer to one.</remarks>
    public static CubicSpline Natural(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPoints(x, y);

        var (width, slope) = Gaps.Measure(x, y);
        var (before, middle, after, total) = JoinEquations(width, slope);

        return new CubicSpline(x.ToArray(), y.ToArray(), SolveTridiagonal(before, middle, after, total));
    }

    /// <summary>The clamped spline, for when the slope at both ends is known.</summary>
    public static CubicSpline Clamped(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, double firstSlope, double lastSlope)
    {
        CheckPoints(x, y);
        CheckFinite(firstSlope, nameof(firstSlope));
        CheckFinite(lastSlope, nameof(lastSlope));

        var (width, slope) = Gaps.Measure(x, y);
        var (before, middle, after, total) = JoinEquations(width, slope);

        // DerivativeAt gives slope_0 - width_0 * (2 * m_0 + m_1) / 6 at the first point, which must be firstSlope
        middle[0] = 2 * width[0];
        after[0] = width[0];
        total[0] = 6 * (slope[0] - firstSlope);

        // and the same from the other side at the last one
        before[^1] = width[^1];
        middle[^1] = 2 * width[^1];
        total[^1] = 6 * (lastSlope - slope[^1]);

        return new CubicSpline(x.ToArray(), y.ToArray(), SolveTridiagonal(before, middle, after, total));
    }

    /// <summary>The height of the curve at $x$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// $x$ is outside the points, so nothing guides the curve.
    /// </exception>
    public double At(double x)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        var (m, mNext) = (_secondDerivatives[i], _secondDerivatives[i + 1]);
        var width = _x[i + 1] - _x[i];

        // how close x is to each end of the gap. Halfway both are 0.5, and at the left point they are 1 and 0
        var left = (_x[i + 1] - x) / width;
        var right = (x - _x[i]) / width;

        // start with the straight line between the two points, and bend it. The bend is 0 at both ends
        // left^3 has second derivative 6 * left / width^2, so the whole has left * m_i + right * m_(i+1)
        var line = left * _y[i] + right * _y[i + 1];
        var bend = (left * left * left - left) * m + (right * right * right - right) * mNext;

        return line + width * width / 6 * bend;
    }

    /// <summary>The derivative at $x$, which is the slope of the curve.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ is outside the points.</exception>
    public double DerivativeAt(double x)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        var (m, mNext) = (_secondDerivatives[i], _secondDerivatives[i + 1]);
        var width = _x[i + 1] - _x[i];
        var left = (_x[i + 1] - x) / width;
        var right = (x - _x[i]) / width;

        // the derivative of At. As x grows by 1, right grows by 1 / width and left falls by as much
        var line = (_y[i + 1] - _y[i]) / width;
        var bend = (3 * right * right - 1) * mNext - (3 * left * left - 1) * m;

        return line + width / 6 * bend;
    }

    /// <summary>The exact area between the curve and the $x$ axis. Area below the axis counts as negative.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An end is outside the points.</exception>
    public double Integral(double from, double to) => Gaps.Area(At, _x, from, to);

    private static double[] NotAKnot(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        var last = x.Length - 1;
        if (last == 1) return [0, 0];

        var (width, slope) = Gaps.Measure(x, y);
        if (last == 2)
        {
            // a parabola has the same second derivative everywhere, and in the middle of each gap its slope is that of
            // the straight line. The two middles are half of the total width apart
            var bend = 2 * (slope[1] - slope[0]) / (width[0] + width[1]);
            return [bend, bend, bend];
        }

        // a natural spline sets m to 0 at both ends, but the true curve is rarely straight there, and then the error
        // near the ends grows with h^2 and not h^4, where h is the width of a gap
        //
        // so use the not-a-knot condition: the first two pieces are one cubic, and so are the last two. The second
        // derivative then follows one line across both gaps: m_0 = m_1 + ratio * (m_1 - m_2), with ratio = h_0 / h_1
        // put that into the first equation, and the same from the other side into the last
        var (before, middle, after, total) = JoinEquations(width, slope);
        var firstRatio = width[0] / width[1];
        middle[1] += before[1] * (1 + firstRatio);
        after[1] -= before[1] * firstRatio;

        var lastRatio = width[last - 1] / width[last - 2];
        middle[last - 1] += after[last - 1] * (1 + lastRatio);
        before[last - 1] -= after[last - 1] * lastRatio;

        // the 0 at each end adds nothing to the equation beside it, so only now fill in the real values
        var m = SolveTridiagonal(before, middle, after, total);
        m[0] = m[1] + firstRatio * (m[1] - m[2]);
        m[last] = m[last - 1] + lastRatio * (m[last - 1] - m[last - 2]);

        return m;
    }

    /// <summary>
    /// One equation for each point, before * m_(i-1) + middle * m_i + after * m_(i+1) = total, where m is the second
    /// derivative. The first and last say m = 0, as in a natural spline.
    /// </summary>
    private static (double[] Before, double[] Middle, double[] After, double[] Total) JoinEquations(
        double[] width, double[] slope)
    {
        var last = width.Length;
        var before = new double[last + 1];
        var middle = new double[last + 1];
        var after = new double[last + 1];
        var total = new double[last + 1];
        middle[0] = 1;
        middle[last] = 1;

        // the pieces on both sides of point i must have the same slope there. From DerivativeAt, that is
        // slope_(i-1) + width_(i-1) * (m_(i-1) + 2 * m_i) / 6 = slope_i - width_i * (2 * m_i + m_(i+1)) / 6
        for (var i = 1; i < last; i++)
        {
            before[i] = width[i - 1];
            middle[i] = 2 * (width[i - 1] + width[i]);
            after[i] = width[i];
            total[i] = 6 * (slope[i] - slope[i - 1]);
        }

        return (before, middle, after, total);
    }

    /// <summary>Solves the equations, and uses middle and total as working space.</summary>
    private static double[] SolveTridiagonal(double[] before, double[] middle, double[] after, double[] total)
    {
        // Gaussian elimination has one entry to remove below each pivot, so the time grows with n and not n^3. The
        // matrix is also strictly diagonally dominant, |middle| > |before| + |after|, so no pivot is tiny and no rows
        // need swapping
        for (var i = 1; i < middle.Length; i++)
        {
            var multiple = before[i] / middle[i - 1];
            middle[i] -= multiple * after[i - 1];
            total[i] -= multiple * total[i - 1];
        }

        var m = new double[middle.Length];
        m[^1] = total[^1] / middle[^1];
        for (var i = m.Length - 2; i >= 0; i--)
        {
            m[i] = (total[i] - after[i] * m[i + 1]) / middle[i];
        }

        return m;
    }
}
