using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between values on a grid with a smooth surface, such as the ground between heights measured at every
/// kilometre. Along $x$ and along $y$ it is a <see cref="CubicSpline"/>, which is called a tensor product of splines.
/// </summary>
/// <remarks>
/// The surface goes through every value, so it also follows any noise, and it can overshoot where the values jump,
/// which a <see cref="BilinearInterpolation"/> never does. For points that are not on a grid, use
/// <see cref="ThinPlateSpline"/>.
/// </remarks>
public sealed class BicubicSpline
{
    private readonly double[] _x;
    private readonly double[] _y;

    // splines along y, two for each x: one through the heights, and one through the second derivatives along x
    private readonly CubicSpline[] _heights;
    private readonly CubicSpline[] _secondDerivatives;

    private BicubicSpline(double[] x, double[] y, CubicSpline[] heights, CubicSpline[] secondDerivatives)
    {
        _x = x;
        _y = y;
        _heights = heights;
        _secondDerivatives = secondDerivatives;
    }

    /// <summary>
    /// Finds the surface with the height <c>values[i, j]</c> at $(x_i, y_j)$, so values has a row for each $x$ and a
    /// column for each $y$. Needs increasing $x$ and $y$.
    /// </summary>
    /// <remarks>
    /// The edges are those of <see cref="CubicSpline.Through"/>, so two rows give straight lines along $x$, and three
    /// give parabolas.
    /// <para>
    /// If there are as many $x$ as $y$, nothing shows that the two were swapped. To check, <c>At(x[0], y[1])</c> is
    /// <c>values[0, 1]</c>.
    /// </para>
    /// </remarks>
    public static BicubicSpline Through(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Matrix<double> values)
    {
        Gaps.CheckGrid(x, y, values);

        var secondDerivatives = new Matrix<double>(x.Length, y.Length);
        for (var j = 0; j < y.Length; j++)
        {
            var alongX = CubicSpline.Through(x, values.Column(j));
            for (var i = 0; i < x.Length; i++)
            {
                secondDerivatives[i, j] = alongX.SecondDerivatives[i];
            }
        }

        return new BicubicSpline(x.ToArray(), y.ToArray(), AlongRows(y, values), AlongRows(y, secondDerivatives));
    }

    /// <summary>The height of the surface at $(x, y)$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ or $y$ is outside the grid.</exception>
    public double At(double x, double y)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        Gaps.CheckInside(_y, y, nameof(y));

        return CurveAlongX(i, row => row.At(y)).At(x);
    }

    /// <summary>
    /// The gradient at $(x, y)$: the partial derivative along $x$, and the one along $y$. It points up the steepest
    /// slope.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ or $y$ is outside the grid.</exception>
    public (double X, double Y) GradientAt(double x, double y)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        Gaps.CheckInside(_y, y, nameof(y));

        return (CurveAlongX(i, row => row.At(y)).DerivativeAt(x), CurveAlongX(i, row => row.DerivativeAt(y)).At(x));
    }

    /// <summary>
    /// The exact volume between the surface and the height 0, over a rectangle such as <c>x: (0, 2), y: (0, 3)</c>.
    /// Volume below 0 counts as negative.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A side of the rectangle is outside the grid.</exception>
    public double Integral((double From, double To) x, (double From, double To) y)
    {
        Gaps.CheckInside(_x, x, nameof(x));
        Gaps.CheckInside(_y, y, nameof(y));

        // cut the volume into slices along y. The area of a slice is another weighted sum of heights, so along x it
        // follows a spline as well, for the reason in CurveAlongX
        var areas = Array.ConvertAll(_heights, row => row.Integral(y.From, y.To));
        var secondDerivatives = Array.ConvertAll(_secondDerivatives, row => row.Integral(y.From, y.To));
        return new CubicSpline(_x, areas, secondDerivatives).Integral(x.From, x.To);
    }

    /// <summary>
    /// The spline along x through one number from each row, such as its height at y. It has only the piece in gap i.
    /// </summary>
    private CubicSpline CurveAlongX(int i, Func<CubicSpline, double> read)
    {
        // the second derivatives of a spline solve linear equations, so each is a weighted sum of the heights. The
        // weights come from the places in _x alone, and are the same at every y. A weighted sum of splines along y is
        // the spline through the weighted sums, so the splines in _secondDerivatives give them at any y, and there are
        // no equations left to solve here
        return new CubicSpline(
            [_x[i], _x[i + 1]],
            [read(_heights[i]), read(_heights[i + 1])],
            [read(_secondDerivatives[i]), read(_secondDerivatives[i + 1])]);
    }

    private static CubicSpline[] AlongRows(ReadOnlySpan<double> y, Matrix<double> values)
    {
        var rows = new CubicSpline[values.Rows];
        for (var i = 0; i < rows.Length; i++)
        {
            rows[i] = CubicSpline.Through(y, values.Row(i));
        }

        return rows;
    }
}
