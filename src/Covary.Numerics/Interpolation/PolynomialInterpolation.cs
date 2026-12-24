using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between $n$ points with the one polynomial of degree at most $n - 1$ through all of them: a line
/// through two, a parabola through three, and so on. It is the most exact choice for a few exact values of a smooth
/// function.
/// </summary>
/// <remarks>
/// With more than about 10 evenly spaced points, it can swing far from the function near the ends (Runge's phenomenon).
/// To check, leave out a point and see if the curve still comes close to it. It is for tens of points, not hundreds.
/// For a table of measurements, use <see cref="MonotoneSpline"/>.
/// <para>For the area, use <c>Integral.Between(curve.At, from, to)</c>, and for the slope <c>Derivative.At</c>.</para>
/// </remarks>
public sealed class PolynomialInterpolation
{
    private readonly double[] _x;
    private readonly double[] _y;

    private PolynomialInterpolation(double[] x, double[] y)
    {
        _x = x;
        _y = y;
    }

    /// <summary>Finds the curve through $(x_0, y_0)$, $(x_1, y_1)$ and so on. Needs increasing $x$.</summary>
    public static PolynomialInterpolation Through(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPoints(x, y);

        return new PolynomialInterpolation(x.ToArray(), y.ToArray());
    }

    /// <summary>The height of the curve at $x$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ is outside the points.</exception>
    /// <exception cref="CalculationException">
    /// The weights of the points are so large near $x$ that their rounding could reach $10^{-8}$ of the largest height.
    /// Or there are hundreds of points, and a weight gets too small or too large for a double.
    /// </exception>
    public double At(double x)
    {
        Gaps.CheckInside(_x, x, nameof(x));

        // Lagrange's formula: each height has a weight that is 1 at its own point and 0 at all the others
        // through (0, 4) and (2, 8), the height at 0.5 is 4 * (0.5 - 2) / (0 - 2) + 8 * (0.5 - 0) / (2 - 0) = 5
        var height = 0.0;
        var size = 0.0;
        var total = 0.0;
        for (var i = 0; i < _x.Length; i++)
        {
            var weight = 1.0;
            for (var j = 0; j < _x.Length; j++)
            {
                if (j != i) weight *= (x - _x[j]) / (_x[i] - _x[j]);
            }

            height += weight * _y[i];
            size += Math.Abs(weight * _y[i]);
            total += weight;
        }

        // in a wide gap beside many narrow ones, the terms can be 1e12 times the heights and cancel, which leaves only
        // their rounding. Allow one epsilon for each factor of a weight, and ask for 8 of the 16 digits
        var rounding = _x.Length * Rounding.MachineEpsilon<double>() * size;

        // the weights add up to 1, because equal heights give a level line. With hundreds of points, some get too small
        // or too large for a double as they are multiplied up, and then they do not
        if (!(rounding <= 1e-8 * _y.Max(Math.Abs) && Math.Abs(total - 1) <= 1e-8))
            throw new CalculationException(
                $"The polynomial through these {_x.Length} points swings so far near {x} that rounding spoils it. " +
                "Use fewer points, or a CubicSpline");

        return height;
    }
}
