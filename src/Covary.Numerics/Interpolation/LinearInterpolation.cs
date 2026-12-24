using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between points with straight lines, as when reading between two rows of a table. Between $(x_0, y_0)$
/// and $(x_1, y_1)$ it is $y_0 + (y_1 - y_0)(x - x_0) / (x_1 - x_0)$.
/// </summary>
/// <remarks>
/// The lines meet at a corner, so there is no slope at a point. For a smooth curve, use <see cref="CubicSpline"/>, or
/// <see cref="MonotoneSpline"/> if it must not overshoot. For a table with two inputs, use
/// <see cref="BilinearInterpolation"/>.
/// </remarks>
public sealed class LinearInterpolation
{
    private readonly double[] _x;
    private readonly double[] _y;

    internal LinearInterpolation(double[] x, double[] y)
    {
        _x = x;
        _y = y;
    }

    /// <summary>Joins $(x_0, y_0)$, $(x_1, y_1)$ and so on. Needs increasing $x$.</summary>
    public static LinearInterpolation Through(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPoints(x, y);

        return new LinearInterpolation(x.ToArray(), y.ToArray());
    }

    /// <summary>The height of the line at $x$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ is outside the points.</exception>
    public double At(double x)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));

        // the same share of the way up as across: a quarter of the gap from (0, 10) to (4, 30) is at x = 1, y = 15
        var share = (x - _x[i]) / (_x[i + 1] - _x[i]);
        return double.Lerp(_y[i], _y[i + 1], share);
    }

    /// <summary>The exact area between the lines and the $x$ axis. Area below the axis counts as negative.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An end is outside the points.</exception>
    public double Integral(double from, double to) => Gaps.Area(At, _x, from, to);
}
