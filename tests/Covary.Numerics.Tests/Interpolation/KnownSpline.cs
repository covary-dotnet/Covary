using Covary.Numerics.Arithmetic;
using Covary.Numerics.Interpolation;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Interpolation;

internal enum SplineEnds { NotAKnot, Natural, Clamped }

/// <summary>
/// A cubic spline that is known everywhere, without solving anything: its second derivatives at the points are chosen,
/// and the heights then follow from left to right. All in fractions, so only the heights that Covary gets are rounded.
/// </summary>
internal sealed class KnownSpline
{
    private static readonly double Epsilon = Rounding.MachineEpsilon<double>();

    private readonly SplineEnds _ends;
    private readonly Fraction[] _x;
    private readonly Fraction[] _y;
    private readonly Fraction[] _width;
    private readonly Fraction[] _slope;
    private readonly Fraction[] _bend;

    // how far rounding can move the second derivative at each point
    private readonly double[] _bendRoom;

    private KnownSpline(SplineEnds ends, double[] x, int[] bends, int firstSlope, double level, double unit)
    {
        (_ends, X) = (ends, x);
        _x = [.. x.Select(place => (Fraction)place)];
        _width = [.. _x.Skip(1).Zip(_x, (next, place) => next - place)];

        // the unit of y, for x in units of the whole range. So the curve bends a few times its own height
        var range = _x[^1] - _x[0];
        var height = (Fraction)unit;
        _bend = [.. x.Select((_, i) => bends[i % bends.Length] * height / (range * range))];
        BendTheEnds();

        // the pieces have the same slope where they join, and this is how much steeper that makes each straight line
        // than the one before. In a gap, the curve starts out width * (2 * bend + next bend) / 6 below its line
        _slope = new Fraction[_width.Length];
        _slope[0] = firstSlope * height / range;
        for (var i = 1; i < _width.Length; i++)
        {
            _slope[i] = _slope[i - 1] + (_width[i - 1] * (_bend[i - 1] + 2 * _bend[i])
                                         + _width[i] * (2 * _bend[i] + _bend[i + 1])) / 6;
        }

        _y = new Fraction[x.Length];
        _y[0] = (Fraction)(level * unit);
        for (var i = 0; i < _width.Length; i++) _y[i + 1] = _y[i] + _width[i] * _slope[i];

        Y = [.. _y.Select(value => value.ToDouble())];
        _bendRoom = FindBendRoom();
    }

    public static Generator<KnownSpline> Draw { get; } =
        from ends in Generate.Enum<SplineEnds>()
        from x in UnevenPlaces.Draw(2, 14)
        from bends in Generate.Between(-9, 9).Array(1, 14)
        from firstSlope in Generate.Between(-9, 9)
        from level in Generate.Elements(0.0, 1, -1000, 1e6)
        from unit in HardNumbers.Unit
        select new KnownSpline(ends, x, bends, firstSlope, level, unit);

    public double[] X { get; }

    public double[] Y { get; }

    public CubicSpline Interpolate() => _ends switch
    {
        SplineEnds.Natural => CubicSpline.Natural(X, Y),
        SplineEnds.Clamped => CubicSpline.Clamped(X, Y, FirstSlope.ToDouble(), LastSlope.ToDouble()),
        _ => CubicSpline.Through(X, Y)
    };

    private Fraction FirstSlope => _slope[0] - _width[0] * (2 * _bend[0] + _bend[1]) / 6;

    private Fraction LastSlope => _slope[^1] + _width[^1] * (_bend[^2] + 2 * _bend[^1]) / 6;

    public override string ToString() =>
        $"{_ends}, x = [{string.Join(", ", X)}], y = [{string.Join(", ", Y)}], "
        + $"slopes at the ends {FirstSlope.ToDouble()} and {LastSlope.ToDouble()}";

    private void BendTheEnds()
    {
        var last = _width.Length;
        if (_ends == SplineEnds.Natural || _ends == SplineEnds.NotAKnot && last == 1) _bend[0] = _bend[last] = 0;
        else if (_ends == SplineEnds.NotAKnot && last == 2) _bend[0] = _bend[2] = _bend[1];
        else if (_ends == SplineEnds.NotAKnot)
        {
            // the first two pieces are one cubic, so the second derivative goes on along the same line
            _bend[0] = _bend[1] + _width[0] / _width[1] * (_bend[1] - _bend[2]);
            _bend[last] = _bend[last - 1] + _width[^1] / _width[^2] * (_bend[last - 1] - _bend[last - 2]);
        }
    }

    // ----- the curve in gap i, at x ------

    public Fraction At(int i, Fraction x)
    {
        // the second derivative goes from bend i to the next in a straight line. Integrate it twice
        var (t, w) = (x - _x[i], _width[i]);
        var start = _slope[i] - w * (2 * _bend[i] + _bend[i + 1]) / 6;
        return _y[i] + t * (start + t * (_bend[i] / 2 + t * (_bend[i + 1] - _bend[i]) / (6 * w)));
    }

    public Fraction DerivativeAt(int i, Fraction x)
    {
        var (t, w) = (x - _x[i], _width[i]);
        var start = _slope[i] - w * (2 * _bend[i] + _bend[i + 1]) / 6;
        return start + t * (_bend[i] + t * (_bend[i + 1] - _bend[i]) / (2 * w));
    }

    /// <summary>The area from the left end of gap i to x.</summary>
    public Fraction AreaBefore(int i, Fraction x)
    {
        var (t, w) = (x - _x[i], _width[i]);
        var start = _slope[i] - w * (2 * _bend[i] + _bend[i + 1]) / 6;
        return t * (_y[i] + t * (start / 2 + t * (_bend[i] / 6 + t * (_bend[i + 1] - _bend[i]) / (24 * w))));
    }

    // ----- how far rounding can move it ------

    public double RoomAt(int i)
    {
        // the curve is up to width^2 / 8 times the bends away from its straight line
        var w = _width[i].ToDouble();
        return 4 * Epsilon * Height(i) + w * w / 8 * Math.Max(_bendRoom[i], _bendRoom[i + 1]);
    }

    public double RoomForDerivative(int i)
    {
        var w = _width[i].ToDouble();
        return 4 * Epsilon * Height(i) / w + w / 2 * Math.Max(_bendRoom[i], _bendRoom[i + 1]);
    }

    /// <summary>For the area over all of gap i, or a part of it.</summary>
    public double RoomForArea(int i)
    {
        // the ends of a strip are doubles, so its middle can be half a step off, where the curve has another height
        var w = _width[i].ToDouble();
        var steepest = Math.Abs(_slope[i].ToDouble()) + w / 2 * Math.Max(Size(_bend[i]), Size(_bend[i + 1]));
        var step = Epsilon * Math.Max(Math.Abs(X[i]), Math.Abs(X[i + 1]));
        return w * (RoomAt(i) + steepest * step);
    }

    private double Height(int i)
    {
        var w = _width[i].ToDouble();
        return Math.Max(Math.Abs(Y[i]), Math.Abs(Y[i + 1])) + w * w / 8 * Math.Max(Size(_bend[i]), Size(_bend[i + 1]));
    }

    private double[] FindBendRoom()
    {
        // the second derivatives m solve w_(i-1) * m_(i-1) + 2 * (w_(i-1) + w_i) * m_i + w_i * m_(i+1) =
        // 6 * (slope_i - slope_(i-1)). Rounding moves each slope, and each term. If all of these errors add up, then
        // the errors of m solve the same equations with a minus before both neighbours
        double[] w = [.. _width.Select(width => width.ToDouble())];
        double[] m = [.. _bend.Select(Size)];
        double[] y = [.. Y.Select(Math.Abs)];
        double[] slope = [.. w.Select((width, i) => 4 * Epsilon * Math.Max(y[i], y[i + 1]) / width)];
        var last = w.Length;
        var room = new double[last + 1];
        var isNotAKnot = _ends == SplineEnds.NotAKnot;
        if (isNotAKnot && last == 1) return room;
        if (isNotAKnot && last == 2)
        {
            var all = 2 * (slope[0] + slope[1]) / (w[0] + w[1]) + 4 * Epsilon * m[1];
            return [all, all, all];
        }

        // each sweep halves what is left
        for (var sweep = 0; sweep < 60; sweep++)
        {
            for (var i = 1; i < last; i++)
            {
                var (before, middle, after) = (w[i - 1], 2 * (w[i - 1] + w[i]), w[i]);
                if (isNotAKnot && i == 1)
                {
                    middle += before * (1 + w[0] / w[1]);
                    after = Math.Abs(after - before * w[0] / w[1]);
                    before = 0;
                }

                if (isNotAKnot && i == last - 1)
                {
                    middle += w[i] * (1 + w[i] / w[i - 1]);
                    before = Math.Abs(before - w[i] * w[i] / w[i - 1]);
                    after = 0;
                }

                var terms = before * m[i - 1] + middle * m[i] + after * m[i + 1];
                room[i] = (6 * (slope[i - 1] + slope[i]) + 4 * Epsilon * terms + before * room[i - 1]
                           + after * room[i + 1]) / middle;
            }

            if (_ends == SplineEnds.Clamped)
            {
                var (first, end) = (Size(FirstSlope), Size(LastSlope));
                room[0] = 3 * (slope[0] + 4 * Epsilon * first) / w[0] + 4 * Epsilon * (m[0] + m[1]) + room[1] / 2;
                room[last] = 3 * (slope[^1] + 4 * Epsilon * end) / w[^1] + 4 * Epsilon * (m[last] + m[last - 1])
                             + room[last - 1] / 2;
            }
        }

        if (isNotAKnot)
        {
            // carrying the line on over a wide end gap also carries on the errors of the two bends that it starts from
            var (first, end) = (w[0] / w[1], w[^1] / w[^2]);
            room[0] = (1 + first) * (room[1] + 4 * Epsilon * m[1]) + first * (room[2] + 4 * Epsilon * m[2]);
            room[last] = (1 + end) * (room[last - 1] + 4 * Epsilon * m[last - 1])
                         + end * (room[last - 2] + 4 * Epsilon * m[last - 2]);
        }

        return room;
    }

    private static double Size(Fraction value) => Math.Abs(value.ToDouble());
}
