using Covary.Numerics.Arithmetic;
using Covary.Numerics.Interpolation;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Interpolation;

/// <summary>
/// Curves through points with uneven gaps, compared in fractions with one that is known, or with what the curve is
/// defined by.
/// </summary>
public class InterpolationRules
{
    private static readonly double Epsilon = Rounding.MachineEpsilon<double>();

    private static Generator<double> Share { get; } = Generate.FloatingPoint(0.0, 1.0);

    [Fact]
    public void CubicSpline_WhenThePointsAreFromASpline_IsThatSpline() =>
        Property.ForAll(KnownSpline.Draw, Share.Array(3, 3), Generate.Between(0, 1000), (known, shares, turn) =>
        {
            var (x, y) = (known.X, known.Y);
            Property.Cover(x.Length > 2 && UnevenPlaces.Unevenness(x) >= 1000, 30, "uneven gaps");
            Property.Cover(x.Length >= 6, 30, "6 points or more");

            var curve = known.Interpolate();

            Assert.Equal(y, x.Select(curve.At));
            for (var i = 0; i < x.Length - 1; i++)
            {
                var at = UnevenPlaces.Between(x[i], x[i + 1], shares[0]);
                AssertClose(known.At(i, (Fraction)at), curve.At(at), known.RoomAt(i));

                // at a point itself, the derivative is that of the gap on its right
                if (at == x[i + 1]) continue;
                AssertClose(known.DerivativeAt(i, (Fraction)at), curve.DerivativeAt(at), known.RoomForDerivative(i));
            }

            var (first, last) = (turn % (x.Length - 1), turn / 31 % (x.Length - 1));
            if (last < first) (first, last) = (last, first);
            var from = UnevenPlaces.Between(x[first], x[first + 1], shares[1]);
            var to = UnevenPlaces.Between(x[last], x[last + 1], shares[2]);
            var area = known.AreaBefore(last, (Fraction)to) - known.AreaBefore(first, (Fraction)from);
            for (var i = first; i < last; i++) area += known.AreaBefore(i, (Fraction)x[i + 1]);

            var room = Enumerable.Range(first, last - first + 1).Sum(known.RoomForArea);
            AssertClose(area, curve.Integral(from, to), room);
            AssertClose(-area, curve.Integral(to, from), room);
        }).CheckOn(200);

    /// <summary>Digits, so that many points are level or turn, and a level that can be large beside them.</summary>
    private static Generator<(double[] X, double[] Y)> Steps { get; } =
        from x in UnevenPlaces.Draw(2, 14)
        from digits in Generate.Between(-9, 9).Array(14, 14)
        from powers in Generate.Frequency((2, Generate.Constant(0)), (1, Generate.Between(-20, 0))).Array(1, 14)
        from level in Generate.Elements(0.0, 1, -1000, 1e6)
        from unit in HardNumbers.Unit
        select (x, x.Select((_, i) => unit * (level + Math.ScaleB(digits[i], powers[i % powers.Length]))).ToArray());

    [Fact]
    public void MonotoneSpline_BetweenTwoPoints_NeverTurnsBack() =>
        Property.ForAll(Steps, Share.Array(1, 5), (points, shares) =>
        {
            var (x, y) = points;
            Property.Cover(x.Length > 2 && UnevenPlaces.Unevenness(x) >= 1000, 30, "uneven gaps");
            var curve = MonotoneSpline.Through(x, y);

            Assert.Equal(y, x.Select(curve.At));

            // exact from the points as they are, so the sign of a line is certain
            double[] line =
            [
                .. Enumerable.Range(0, x.Length - 1).Select(i =>
                    (((Fraction)y[i + 1] - (Fraction)y[i]) / ((Fraction)x[i + 1] - (Fraction)x[i])).ToDouble())
            ];
            for (var i = 1; i < line.Length; i++)
            {
                AssertIsBetweenTheLines(line[i - 1], line[i], curve.DerivativeAt(x[i]));
            }

            for (var i = 0; i < line.Length; i++)
            {
                var (low, high) = (Math.Min(y[i], y[i + 1]), Math.Max(y[i], y[i + 1]));
                var (up, room) = (Math.Sign(line[i]), 8 * Epsilon * Math.Max(Math.Abs(low), Math.Abs(high)));
                var before = y[i];
                foreach (var share in shares.Order())
                {
                    var at = UnevenPlaces.Between(x[i], x[i + 1], share);
                    var height = curve.At(at);

                    Assert.InRange(height, low, high);
                    Assert.True(up * (height - before) >= -room, $"it turns back at {at:R}");
                    Assert.True(up * curve.DerivativeAt(at) >= -1e-14 * Math.Abs(line[i]), $"the slope at {at:R}");
                    AssertClose(Hermite(x, y, i, curve, (Fraction)at), height, room);
                    before = height;
                }
            }
        }).CheckOn(300);

    /// <summary>Level where the points turn, and otherwise no steeper or flatter than both lines beside it.</summary>
    private static void AssertIsBetweenTheLines(double before, double after, double slope)
    {
        if (Math.Sign(before) * Math.Sign(after) <= 0) Assert.Equal(0, slope);
        else
        {
            var (a, b) = (Math.Abs(before), Math.Abs(after));
            Assert.InRange(slope * Math.Sign(before), Math.Min(a, b) * (1 - 1e-14), Math.Max(a, b) * (1 + 1e-14));
        }
    }

    /// <summary>The cubic in gap i with the heights of both points, and the slopes that the curve has there.</summary>
    private static Fraction Hermite(double[] x, double[] y, int i, MonotoneSpline curve, Fraction at)
    {
        var (start, end) = ((Fraction)y[i], (Fraction)y[i + 1]);
        var width = (Fraction)x[i + 1] - (Fraction)x[i];
        var t = (at - (Fraction)x[i]) / width;
        var (slope, slopeNext) = ((Fraction)curve.DerivativeAt(x[i]), (Fraction)curve.DerivativeAt(x[i + 1]));

        // the straight line, and then what each slope adds to it. Each of those terms is 0 at both ends
        var (extra, extraNext) = (width * slope - (end - start), width * slopeNext - (end - start));
        return start + t * (end - start) + t * (1 - t) * (1 - t) * extra - t * t * (1 - t) * extraNext;
    }

    [Fact]
    public void PolynomialInterpolation_WhenThePointsAreFromAPolynomial_IsItOrThrows() =>
        Property.ForAll(
            Generate.OneOf(UnevenPlaces.Draw(2, 20), UnevenPlaces.Draw(15, 30)),
            Generate.Between(-9, 9).Array(1, 20).Select(digits => digits.Concat(digits).Concat(digits).ToArray()),
            Generate.Tuple(
                HardNumbers.Unit, Generate.OneOf(Generate.Constant(0), Generate.Between(0, 100)), Share),
            (x, digits, drawn) =>
            {
                var (unit, gap, share) = drawn;
                var coefficients = digits.Take(x.Length).ToArray();
                Property.Cover(coefficients.Length >= 6, 30, "degree 5 or more");

                // in t = (x - middle) / width, because the powers of x itself could be of any size
                var middle = (Fraction)x[x.Length / 2];
                var width = (Fraction)Math.ScaleB(1, Math.ILogB(x[^1] - x[0]));
                Fraction P(double at)
                {
                    var t = ((Fraction)at - middle) / width;
                    return (Fraction)unit * coefficients.Reverse().Aggregate((Fraction)0, (sum, c) => sum * t + c);
                }

                double[] y = [.. x.Select(place => P(place).ToDouble())];
                var curve = PolynomialInterpolation.Through(x, y);

                Assert.Equal(y, x.Select(curve.At));

                // often the first gap, as the curve swings most near the ends
                var i = gap % (x.Length - 1);
                var at = UnevenPlaces.Between(x[i], x[i + 1], share);

                // the height is a sum of weight * y, and each weight has a factor for every other point
                double[] weights =
                [
                    .. x.Select(own => Math.Abs(x.Where(other => other != own)
                        .Aggregate(1.0, (product, other) => product * ((at - other) / (own - other)))))
                ];
                var terms = weights.Zip(y, (weight, height) => weight * Math.Abs(height)).Sum();
                var limit = 1e-8 * y.Max(Math.Abs);

                // it refuses if n epsilons of the terms reach the limit, or if rounding moves the sum of the weights,
                // which is 1, by 1e-8
                var rounding = x.Length * Epsilon * terms;
                var mustThrow = rounding > 1.01 * limit;
                var mayThrow = rounding > 0.99 * limit || 2 * x.Length * Epsilon * weights.Sum() > 1e-8;
                Property.Cover(mustThrow, 5, "the weights are too large");
                Property.Cover(!mayThrow && weights.Sum() > 100, 3, "large weights that it must accept");

                double actual;
                try
                {
                    actual = curve.At(at);
                }
                catch (CalculationException) when (mayThrow)
                {
                    return;
                }

                Assert.False(mustThrow);

                // each factor rounds up to 4 times by half an epsilon
                AssertClose(P(at), actual, 2 * rounding);
            }).CheckOn(150);

    private static void AssertClose(Fraction expected, double actual, double room) =>
        Assert.InRange(Math.Abs(((Fraction)actual - expected).ToDouble()), 0, room);
}
