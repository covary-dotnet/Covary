using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between points with a smooth curve that never overshoots. Between two points it only rises or only
/// falls, so it stays above 0 if they do. Also called PCHIP, a piecewise cubic Hermite interpolating polynomial.
/// </summary>
/// <remarks>
/// It can only turn at a point, so a peak between two points is cut off. For points from a smooth function,
/// <see cref="CubicSpline"/> is closer.
/// </remarks>
public sealed class MonotoneSpline
{
    private readonly double[] _x;
    private readonly double[] _y;

    // the slope of the curve at each point
    private readonly double[] _slopes;

    private MonotoneSpline(double[] x, double[] y, double[] slopes)
    {
        _x = x;
        _y = y;
        _slopes = slopes;
    }

    /// <summary>Finds the curve through $(x_0, y_0)$, $(x_1, y_1)$ and so on. Needs increasing $x$.</summary>
    public static MonotoneSpline Through(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPoints(x, y);

        return new MonotoneSpline(x.ToArray(), y.ToArray(), FindSlopes(x, y));
    }

    /// <summary>The height of the curve at $x$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ is outside the points.</exception>
    public double At(double x)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        var (y, yNext) = (_y[i], _y[i + 1]);
        var width = _x[i + 1] - _x[i];
        var left = (_x[i + 1] - x) / width;
        var right = (x - _x[i]) / width;

        // start along the slope at each point, and stop a third of the way across the gap
        var afterLeft = y + width / 3 * _slopes[i];
        var beforeRight = yNext - width / 3 * _slopes[i + 1];

        // the curve is a weighted average of the four heights (a Bezier curve). The weights are the terms of
        // (left + right)^3 = 1
        var height = left * left * left * y
                     + 3 * left * left * right * afterLeft
                     + 3 * left * right * right * beforeRight
                     + right * right * right * yNext;

        // an average cannot leave the range of its heights, but its last digit can, and root(-1e-17) is NaN
        return Math.Clamp(height, Math.Min(y, yNext), Math.Max(y, yNext));
    }

    /// <summary>The derivative at $x$, which is the slope of the curve.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ is outside the points.</exception>
    public double DerivativeAt(double x)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        var (slope, slopeNext) = (_slopes[i], _slopes[i + 1]);
        var width = _x[i + 1] - _x[i];
        var left = (_x[i + 1] - x) / width;
        var right = (x - _x[i]) / width;

        // the derivative of At, with the terms sorted by slope. All three are equal on a straight line
        var line = (_y[i + 1] - _y[i]) / width;
        return left * left * slope + 2 * left * right * (3 * line - slope - slopeNext) + right * right * slopeNext;
    }

    /// <summary>The exact area between the curve and the $x$ axis. Area below the axis counts as negative.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An end is outside the points.</exception>
    public double Integral(double from, double to) => Gaps.Area(At, _x, from, to);

    private static double[] FindSlopes(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        var (width, line) = Gaps.Measure(x, y);
        if (line.Length == 1) return [line[0], line[0]];

        // keep every slope between 0 and 3 times that of the straight line in the gaps beside it. Then a third of the
        // way across, afterLeft and beforeRight in At are still between the two points, and so is the curve
        // Fritsch and Carlson (1980) show that it cannot turn back either
        var slopes = new double[x.Length];
        for (var i = 1; i < line.Length; i++)
        {
            // where the points turn, the curve must be level
            if (Math.Sign(line[i - 1]) * Math.Sign(line[i]) <= 0) continue;

            // a weighted harmonic mean stays close to the smaller slope: that of 1 and 100 is about 2. Each weight is
            // at least a third of their total, so the mean is at most 3 times the smaller slope
            var weightBefore = width[i - 1] + 2 * width[i];
            var weightAfter = 2 * width[i - 1] + width[i];
            slopes[i] = (weightBefore + weightAfter) / (weightBefore / line[i - 1] + weightAfter / line[i]);
        }

        slopes[0] = EndSlope(width[0], width[1], line[0], line[1]);
        slopes[^1] = EndSlope(width[^1], width[^2], line[^1], line[^2]);

        return slopes;
    }

    private static double EndSlope(double width, double nextWidth, double line, double nextLine)
    {
        // the slope of the parabola through the three points, kept between 0 and 3 * line
        var parabola = line + width * (line - nextLine) / (width + nextWidth);

        return Math.Clamp(parabola, Math.Min(0, 3 * line), Math.Max(0, 3 * line));
    }
}
