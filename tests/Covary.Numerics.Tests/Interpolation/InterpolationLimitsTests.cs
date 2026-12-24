using Covary.Numerics.Interpolation;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Interpolation;

/// <summary>Points that are crowded, far from 0 or many, and both sides of what each curve accepts.</summary>
public class InterpolationLimitsTests
{
    private static readonly double[] Units = [1e-6, 1, 1e6];

    private static readonly (double Width, double Height)[] UnitPairs =
        [.. Units.SelectMany(width => Units.Select(height => (width, height)))];

    [Theory]
    [InlineData(0)]
    [InlineData(1000)]
    public void PolynomialAt_WhenTwoPointsAreClose_AnswersUntilRoundingTakesEightDigits(double constant)
    {
        foreach (var (width, height) in UnitPairs)
        {
            // the points 0 to 7 and one just beside 3, all on a parabola, so the curve through them is that parabola
            // the two close points get weights of about 1 / gap that cancel
            double F(double x) => height * (constant + (x - 2) * (x - 5));
            double At(double gap)
            {
                double[] x = [0, 1, 2, 3, 3 + gap, 4, 5, 6, 7];
                return PolynomialInterpolation.Through([.. x.Select(v => v * width)], [.. x.Select(F)]).At(3.5 * width);
            }

            Assert.Equal(F(3.5), At(1e-5), 1e-8 * F(7));
            Assert.Throws<CalculationException>(() => At(1e-8));
        }
    }

    [Fact]
    public void PolynomialAt_WhenOnlyOnePointIsOffTheAxis_IsItsWeight()
    {
        // 1 at 0, and 0 at 1 to 7 and just beside 3. So the curve is the product of (x - x_j) / (0 - x_j)
        // the two close points add nothing to it, though their weights are 1e7 and only cancel to within 1e-9
        for (var i = 1; i <= 20; i++)
        {
            double[] x = [0, 1, 2, 3, 3 + i * 1e-7, 4, 5, 6, 7];
            var curve = PolynomialInterpolation.Through(x, [1, .. new double[8]]);

            var expected = x.Skip(1).Aggregate(1.0, (product, at) => product * (3.5 - at) / -at);
            Assert.Equal(expected, curve.At(3.5), 1e-14);
        }
    }

    [Theory]
    [InlineData(1e-2)]
    [InlineData(1e-6)]
    [InlineData(1e-10)]
    public void Splines_WhenGapsAreVeryUneven_StillFollowALine(double gap)
    {
        // crowds of three points between gaps of 1, up to 300 points. A line has no bend to share out between them
        foreach (var count in new[] { 2, 3, 100 })
            foreach (var unit in Units)
            {
                double[] x = [.. Enumerable.Range(0, 3 * count).Select(i => (i / 3 + i % 3 * gap) * unit)];
                double[] y = [.. x.Select(v => 3 * v)];
                Func<double, double>[] curves =
                [
                    CubicSpline.Through(x, y).At,
                    CubicSpline.Natural(x, y).At,
                    CubicSpline.Clamped(x, y, 3, 3).At,
                    MonotoneSpline.Through(x, y).At,
                    LinearInterpolation.Through(x, y).At
                ];

                foreach (var curve in curves)
                    foreach (var at in new[] { 0.3, 0.9, count - 1.5 })
                    {
                        // rounding moves the slope in a narrow gap, and a wide one beside it carries that on
                        var error = Math.Abs(curve(at * unit) - 3 * at * unit) / (count * unit);
                        Assert.True(
                            error <= 1e-15 / gap, $"{count} crowds {gap} wide, unit {unit}, at {at}: {error:R}");
                    }
            }
    }

    [Theory]
    [InlineData(739_000, 1)] // days since the year 1
    [InlineData(1.7e9, 60)] // Unix seconds, a minute apart
    [InlineData(-1e-3, 1e-6)]
    public void Splines_WhenXIsFarFromZero_FindTheCubic(double start, double gap)
    {
        double F(double u) => ((u - 7) * u + 3) * u + 1e6;
        double[] x = [.. Enumerable.Range(0, 200).Select(i => start + gap * i)];
        double[] y = [.. x.Select(v => F((v - start) / gap / 20))];

        var curve = CubicSpline.Through(x, y);

        for (var i = 0; i < 199; i++)
        {
            var at = x[i] + gap / 4;
            Assert.Equal(F((at - start) / gap / 20), curve.At(at), 1e-8);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ThinPlate_WhenTwoPointsAreClose_AcceptsThemFromAMillionthOfTheSpreadOn(double unit)
    {
        foreach (var origin in new[] { 0, 1000 * unit })
        {
            // the spread is 1 unit, and the last point is beside the second
            Matrix<double> Points(double apart) =>
                Place(origin, unit, (0, 0), (1, 0.25), (0.5, 1), (0.25, 0.5), (1, 0.25 + apart));
            double[] values = [1, 2, 0, 4, 2.5];

            var points = Points(1.2e-6);
            var plate = ThinPlateSpline.Through(points, values);
            for (var i = 0; i < values.Length; i++)
            {
                Assert.Equal(values[i], plate.At(points[i, 0], points[i, 1]), 1e-6);
            }

            var error = Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(Points(0.8e-6), values));
            Assert.StartsWith("Points 1 and 4 are equal, to within a millionth", error.Message);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ThinPlate_WhenPointsAreAlmostOnALine_NeedsThemAMillionthOffIt(double unit)
    {
        foreach (var origin in new[] { 0, 1000 * unit })
        {
            // on the line y = x / 2, but for the middle one. The heights are those of a plane, x + y
            Matrix<double> Points(double off) =>
                Place(origin, unit, (0, 0), (0.25, 0.125), (0.5, 0.25 + off), (0.75, 0.375), (1, 0.5));
            double[] Heights(Matrix<double> points) =>
                [.. Enumerable.Range(0, 5).Select(i => (points[i, 0] + points[i, 1] - 2 * origin) / unit)];

            var points = Points(1e-5);
            Assert.Equal(
                0.9,
                ThinPlateSpline.Through(points, Heights(points)).At(origin + 0.6 * unit, origin + 0.3 * unit),
                1e-6);

            var error = Assert.Throws<ArgumentException>(
                () => ThinPlateSpline.Through(Points(1e-7), Heights(Points(1e-7))));
            Assert.StartsWith("The points are all on one line", error.Message);
        }
    }

    private static Matrix<double> Place(double origin, double unit, params (double X, double Y)[] points) =>
        Matrix<double>.Create(points.Length, 2, (i, j) => origin + unit * (j == 0 ? points[i].X : points[i].Y));
}
