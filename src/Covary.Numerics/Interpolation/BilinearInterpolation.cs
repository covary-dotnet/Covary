using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between values on a grid with straight lines along $x$ and $y$, as when reading a table with two
/// inputs, such as the density of a gas by pressure and temperature. In each cell of the grid it is
/// $a + bx + cy + dxy$.
/// </summary>
/// <remarks>
/// It never leaves the range of the four values around a point, but it has a crease along every line of the grid. For
/// a smooth surface, use <see cref="BicubicSpline"/>.
/// </remarks>
public sealed class BilinearInterpolation
{
    private readonly double[] _x;
    private readonly double[] _y;

    // the lines along y, one for each x
    private readonly LinearInterpolation[] _rows;

    private BilinearInterpolation(double[] x, double[] y, LinearInterpolation[] rows)
    {
        _x = x;
        _y = y;
        _rows = rows;
    }

    /// <summary>
    /// Finds the surface with the height <c>values[i, j]</c> at $(x_i, y_j)$, so values has a row for each $x$ and a
    /// column for each $y$. Needs increasing $x$ and $y$.
    /// </summary>
    /// <remarks>
    /// If there are as many $x$ as $y$, nothing shows that the two were swapped. To check, <c>At(x[0], y[1])</c> is
    /// <c>values[0, 1]</c>.
    /// </remarks>
    public static BilinearInterpolation Through(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, Matrix<double> values)
    {
        Gaps.CheckGrid(x, y, values);

        var rows = new LinearInterpolation[x.Length];
        for (var i = 0; i < rows.Length; i++)
        {
            rows[i] = LinearInterpolation.Through(y, values.Row(i));
        }

        return new BilinearInterpolation(x.ToArray(), y.ToArray(), rows);
    }

    /// <summary>The height of the surface at $(x, y)$.</summary>
    /// <exception cref="ArgumentOutOfRangeException">$x$ or $y$ is outside the grid.</exception>
    public double At(double x, double y)
    {
        var i = Gaps.IndexAt(_x, x, nameof(x));
        Gaps.CheckInside(_y, y, nameof(y));

        // read the row on each side of x at y, and then between the two
        return new LinearInterpolation([_x[i], _x[i + 1]], [_rows[i].At(y), _rows[i + 1].At(y)]).At(x);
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

        // cut the volume into slices along y. Between two rows the area of a slice follows a straight line too
        var areas = Array.ConvertAll(_rows, row => row.Integral(y.From, y.To));
        return new LinearInterpolation(_x, areas).Integral(x.From, x.To);
    }
}
