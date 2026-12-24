using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// Interpolates between values at scattered points, such as the rain at some weather stations. On a map, the surface is
/// that of a thin metal plate, held at every value, that bends as little as it can. It is a plane plus a sum of radial
/// basis functions $r^2 \log r$, where $r$ is the distance to each point.
/// </summary>
/// <remarks>
/// The surface goes through every value, so it also follows any noise, and two close points with different values make
/// a steep slope that it carries on. If the values have noise, or to know how far to trust the surface, fit a
/// GaussianProcess from Covary.GaussianProcesses instead. For values on a grid, <see cref="BicubicSpline"/> is much
/// faster. For one input, use <see cref="CubicSpline"/>: there the same formula bends more than it has to.
/// </remarks>
public sealed class ThinPlateSpline
{
    // the smallest and largest value of each input, and the widest of these ranges
    private readonly (double From, double To)[] _box;
    private readonly double _width;

    // the points, with the middle of the box at 0 and its longest side as the unit
    private readonly Matrix<double> _places;

    // a weight for each point, then the height of the plane in the middle, and its slope along each input
    private readonly Vector<double> _weights;

    private ThinPlateSpline(Matrix<double> points, ReadOnlySpan<double> values)
    {
        _box = new (double, double)[points.Columns];
        for (var j = 0; j < _box.Length; j++)
        {
            var column = points.Column(j).AsSpan();
            _box[j] = (TensorPrimitives.Min(column), TensorPrimitives.Max(column));
        }

        _width = _box.Max(side => side.To - side.From);
        _places = Matrix<double>.Create(points.Rows, points.Columns, (i, j) => Place(points[i, j], j));
        CheckApart(_places, nameof(points));

        _weights = Solve(values);
    }

    /// <summary>
    /// Finds the surface that has the height <c>values[i]</c> at row $i$ of points. The points have a column for each
    /// input, so two for a map.
    /// </summary>
    /// <remarks>
    /// The surface depends on the distances between the points, which add up all inputs. So give these the same units,
    /// or divide each column by its spread.
    /// <para>
    /// For $n$ points, the time grows with $n^3$ and the memory with $n^2$, so it suits up to a few thousand.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// Two points are equal, or all are on one line, to within a millionth of their spread.
    /// </exception>
    public static ThinPlateSpline Through(Matrix<double> points, ReadOnlySpan<double> values)
    {
        // a plane over x and y has 3 unknowns, so it needs 3 points
        if (points.Columns == 0) throw new ArgumentException("At least one input is required", nameof(points));
        if (points.Rows <= points.Columns)
            throw new ArgumentException(
                $"Expected a row for each point, and at least {points.Columns + 1} for {points.Columns} inputs, but " +
                $"got {points.Rows}",
                nameof(points));
        MatrixChecks.CheckFinite(points, nameof(points));

        if (values.Length != points.Rows)
            throw new ArgumentException($"Expected {points.Rows} values, but got {values.Length}", nameof(values));
        CheckFinite(values, nameof(values));

        return new ThinPlateSpline(points, values);
    }

    /// <summary>The height of the surface at a point, such as <c>At(3, 4)</c>.</summary>
    /// <remarks>
    /// The point must be in the box around the points. In a corner of the box with no points near it, the surface is
    /// only a guess that carries on the slope of the others. If they lie almost on a line, as along a road, it can be
    /// far above or below every value there.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">An input is outside the range of the points.</exception>
    public double At(params ReadOnlySpan<double> point)
    {
        if (point.Length != _box.Length)
            throw new ArgumentException($"Expected {_box.Length} inputs, but got {point.Length}", nameof(point));

        var place = new double[point.Length];
        for (var j = 0; j < place.Length; j++)
        {
            var (from, to) = _box[j];
            if (!(point[j] >= from && point[j] <= to))
                throw new ArgumentOutOfRangeException(
                    nameof(point), point[j], $"Input {j} must be from {from} to {to}, where the points are");
            place[j] = Place(point[j], j);
        }

        return TensorPrimitives.Dot(Terms(place), _weights.AsSpan());
    }

    /// <summary>Finds the weights that make the surface go through the values.</summary>
    private Vector<double> Solve(ReadOnlySpan<double> values)
    {
        // over x and y, the surface is a plane with a hill or a hollow around each point:
        // f(x, y) = sum_i(w_i * r_i^2 * log(r_i)) + a + b * x + c * y, where r_i is the distance to point i
        // n points give n equations, f(x_i, y_i) = value_i, for n + 3 unknowns
        //
        // the w_i are the forces that hold the plate, up to a factor. It is at rest, so they add up to 0, and so do
        // their moments: sum_i(w_i) = sum_i(w_i * x_i) = sum_i(w_i * y_i) = 0, which are the 3 equations left. A plane
        // needs no force at all, so no w_i can give it, and it has terms of its own
        var points = _places.Rows;
        var size = points + _places.Columns + 1;
        var equations = new Matrix<double>(size, size);
        var heights = new Vector<double>(size);
        for (var i = 0; i < points; i++)
        {
            var terms = Terms(_places.Row(i));
            terms.CopyTo(equations.WritableRow(i));
            heights[i] = values[i];

            // the last 3 equations hold the same 1, x_i and y_i as the last 3 columns
            for (var k = points; k < size; k++) equations[k, i] = terms[k];
        }

        return Lu<double>.Factorize(equations).Solve(heights);
    }

    /// <summary>What each weight counts for at a place: r^2 * log(r) for each point, and then 1, x and y.</summary>
    private double[] Terms(ReadOnlySpan<double> place)
    {
        var terms = new double[_places.Rows + place.Length + 1];
        for (var i = 0; i < _places.Rows; i++)
        {
            // log(r) = log(r^2) / 2, which saves a root. At the point itself, r^2 * log(r) goes to 0 with r
            var squared = SquaredDistance(place, _places.Row(i));
            terms[i] = squared == 0 ? 0 : squared * Math.Log(squared) / 2;
        }

        terms[_places.Rows] = 1;
        place.CopyTo(terms.AsSpan(_places.Rows + 1));
        return terms;
    }

    /// <summary>Where a value of input j lies, from -1/2 to 1/2 for the widest input.</summary>
    /// <remarks>
    /// The unit does not change the surface: log(s * r) = log(s) + log(r), and the w_i in Solve make the sum of
    /// w_i * r_i^2 * log(s) a constant. But large units, such as 4,500,000 metres north, would lose digits.
    /// </remarks>
    private double Place(double value, int j)
    {
        var (from, to) = _box[j];
        return (value - (from + (to - from) / 2)) / _width;
    }

    /// <summary>Checks that no two points are equal, and that they are not all on one line.</summary>
    private static void CheckApart(Matrix<double> places, string name)
    {
        // a slope between two points that are closer than this depends on the last digits of their values
        const double closest = 1e-6;

        for (var i = 1; i < places.Rows; i++)
        {
            for (var j = 0; j < i; j++)
            {
                if (!(SquaredDistance(places.Row(i), places.Row(j)) > closest * closest))
                    throw new ArgumentException(
                        $"Points {j} and {i} are equal, to within a millionth of the spread of the points. Keep one, " +
                        "with the mean of their values",
                        name);
            }
        }

        // the points must decide the plane a + b * x + c * y. If they are all on one line, it can turn about that line,
        // and then a combination of the columns 1, x and y is 0
        var plane = Matrix<double>.Create(places.Rows, places.Columns + 1, (i, k) => k == 0 ? 1 : places[i, k - 1]);
        if (Svd<double>.Factorize(plane).ConditionNumber > 1 / closest)
            throw new ArgumentException(
                "The points are all on one line, or for more than two inputs on one plane, to within a millionth of " +
                "their spread. Leave out an input, or if their units are very different, divide each by its spread",
                name);
    }

    private static double SquaredDistance(ReadOnlySpan<double> place, ReadOnlySpan<double> other)
    {
        var sum = 0.0;
        for (var j = 0; j < place.Length; j++)
        {
            var difference = place[j] - other[j];
            sum += difference * difference;
        }

        return sum;
    }
}
