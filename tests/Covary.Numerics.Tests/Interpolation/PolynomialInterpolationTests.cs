using Covary.Numerics.Interpolation;

namespace Covary.Numerics.Tests.Interpolation;

public class PolynomialInterpolationTests
{
    [Fact]
    public void At_WhenPointsLieOnAParabola_FindsIt()
    {
        // 6 - 5x + x^2 is 6 at 0, 2 at 1 and 2 at 4. At 2 it is 0, and at 3 it is 0 too
        var parabola = PolynomialInterpolation.Through([0, 1, 4], [6, 2, 2]);

        Assert.Equal(0, parabola.At(2), 1e-14);
        Assert.Equal(0, parabola.At(3), 1e-14);
        Assert.Equal([6, 2, 2], new double[] { 0, 1, 4 }.Select(parabola.At));
    }

    [Fact]
    public void Through_WhenGivenTwelveExactValues_IsCloserThanASpline()
    {
        // the error is at most h^12 / 48 for sin, with gaps of h = 3/11, and that is 3.5e-9
        var x = Enumerable.Range(0, 12).Select(i => 3.0 * i / 11).ToArray();
        var y = x.Select(Math.Sin).ToArray();

        double Error(Func<double, double> curve) =>
            Enumerable.Range(0, 301).Max(i => Math.Abs(curve(0.01 * i) - Math.Sin(0.01 * i)));

        Assert.True(Error(PolynomialInterpolation.Through(x, y).At) < 3.5e-9);
        Assert.True(Error(CubicSpline.Through(x, y).At) > 1e-5);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void At_WhenXIsFarFromZero_KeepsTheDigits(double unit)
    {
        // exact fractions give 9849/64 in the year 1950
        double[] years = [1900, 1920, 1940, 1960, 1980, 2000];
        double[] millions = [76, 106, 132, 179, 227, 281];
        var population = PolynomialInterpolation.Through(years.Select(year => year * unit).ToArray(), millions);

        Assert.Equal(9849.0 / 64, population.At(1950 * unit), 1e-12);
    }

    [Fact]
    public void At_WhenPointsAreEven_SwingsNearTheEndsAsRungeFound()
    {
        // 1 / (1 + 25x^2) at -1, -0.8, ..., 1. At 0.95 it is 0.04, and the polynomial is 1.92, from exact fractions
        var x = Enumerable.Range(-5, 11).Select(i => i / 5.0).ToArray();
        var curve = PolynomialInterpolation.Through(x, x.Select(at => 1 / (1 + 25 * at * at)).ToArray());

        Assert.Equal(3566185871.0 / 1853882368, curve.At(0.95), 1e-13);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(23)]
    public void At_WhenAGapIsMuchWiderThanTheOthers_ThrowsCalculationExceptionOnlyThere(int count)
    {
        // 0, and then 40, 41, 42 and so on. With 10 points, rounding could reach 6e-7 at 20
        double[] x = [0, .. Enumerable.Range(40, count - 1).Select(i => (double)i)];
        var curve = PolynomialInterpolation.Through(x, x.Select(at => Math.Sin(at / 40)).ToArray());

        var error = Assert.Throws<CalculationException>(() => curve.At(20));
        Assert.Contains($"{count} points swings so far near 20", error.Message);
        Assert.Equal(Math.Sin(45.5 / 40), curve.At(45.5), 1e-10);
    }

    [Fact]
    public void At_WhenThereAreHundredsOfPoints_IsRightOrThrows()
    {
        // crowded towards the ends, so that the curve does not swing. But a weight is a product of 699 factors, which
        // can get too small or too large for a double on the way
        var x = Enumerable.Range(0, 700).Select(i => -Math.Cos((i + 0.5) * Math.PI / 700)).ToArray();
        var curve = PolynomialInterpolation.Through(x, x.Select(at => Math.Sin(3 * at)).ToArray());

        var refused = 0;
        for (var i = -49; i < 50; i++)
        {
            try
            {
                Assert.Equal(Math.Sin(0.06 * i), curve.At(0.02 * i), 1e-8);
            }
            catch (CalculationException)
            {
                refused++;
            }
        }

        // from -0.98 to -0.66, where weights get too small, and from 0.6 to 0.98, where they get too large
        Assert.Equal(37, refused);
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(3.001)]
    [InlineData(double.NaN)]
    public void At_WhenXIsOutsideThePoints_ThrowsArgumentOutOfRangeException(double x)
    {
        var line = PolynomialInterpolation.Through([0, 3], [1, 2]);

        Assert.Throws<ArgumentOutOfRangeException>("x", () => line.At(x));
    }

    [Fact]
    public void Through_WhenPointsAreNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentException>("x", () => PolynomialInterpolation.Through([1], [1]));
        Assert.Throws<ArgumentException>("x", () => PolynomialInterpolation.Through([0, 2, 2], [1, 2, 3]));
        Assert.Throws<ArgumentException>("y", () => PolynomialInterpolation.Through([0, 1], [1, double.NaN]));
    }

    [Fact]
    public void Through_WhenPointsChangeLater_KeepsTheCurve()
    {
        double[] x = [0, 1];
        double[] y = [0, 1];
        var line = PolynomialInterpolation.Through(x, y);

        x[1] = 5;
        y[1] = 5;

        Assert.Equal(1, line.At(1));
    }
}
