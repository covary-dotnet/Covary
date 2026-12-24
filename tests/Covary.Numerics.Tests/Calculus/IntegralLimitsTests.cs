using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>Integral.Between along rows of functions with a known area, and both sides of what it accepts.</summary>
public class IntegralLimitsTests
{
    private const double Infinity = double.PositiveInfinity;

    private static readonly double[] Units = [1e-6, 1, 1e6];

    private static readonly (double Width, double Height)[] UnitPairs =
        [.. Units.SelectMany(width => Units.Select(height => (width, height)))];

    [Fact]
    public void Between_ForPlainCurvesInAnyUnits_FindsEveryArea()
    {
        // an ordinary curve, a root at an end, an end where f is infinite, one or two infinite ends, and areas of 0
        (string Name, Func<double, double> F, double From, double To, double Area)[] curves =
        [
            ("x^2", x => x * x, 0, 3, 9),
            ("sin(x)", Math.Sin, 0, Math.PI, 2),
            ("1 / x", x => 1 / x, 1, 1000, Math.Log(1000)),
            ("root(x)", Math.Sqrt, 0, 1, 2.0 / 3),
            ("1 / root(x)", x => 1 / Math.Sqrt(x), 0, 1, 2),
            ("log(x)", Math.Log, 0, 1, -1),
            ("e^-x", x => Math.Exp(-x), 0, Infinity, 1),
            ("e^x", Math.Exp, -Infinity, 0, 1),
            ("e^-x / root(x)", x => Math.Exp(-x) / Math.Sqrt(x), 0, Infinity, Math.Sqrt(Math.PI)),
            ("1 / (1 + x^2)", x => 1 / (1 + x * x), -Infinity, Infinity, Math.PI),
            ("a bell at 5", x => Math.Exp(-(x - 5) * (x - 5) * Math.PI), 0, Infinity, 1),
            ("x - 1/2", x => x - 0.5, 0, 1, 0),
            ("sin(x) over a wave", Math.Sin, 0, 2 * Math.PI, 0),
            ("(1 - x) * e^-x", x => (1 - x) * Math.Exp(-x), 0, Infinity, 0),
            ("0", _ => 0, 0, 1, 0)
        ];

        foreach (var (name, f, from, to, area) in curves)
            foreach (var (width, height) in UnitPairs)
            {
                double Between(double start, double end) =>
                    Integral.Between(x => height * f(x / width), start * width, end * width) / (width * height);

                // the sizes of the parts are 0.25 to 9 here, and the accuracy is relative to them
                var error = Math.Max(Math.Abs(Between(from, to) - area), Math.Abs(Between(to, from) + area));
                Assert.True(
                    error <= 1e-9 * Math.Max(1, Math.Abs(area)),
                    $"{name}, units {width} and {height}: off by {error:R}");
            }
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(0, 86_400)]
    [InlineData(2020, 2026)] // years
    [InlineData(1e4, 1e4 + 1)]
    [InlineData(45_000, 45_365)] // days in a spreadsheet
    [InlineData(1.7e9, 1.7e9 + 86_400)] // a day of Unix seconds
    public void Between_WhenAStepIsAnywhereInARangeFarFromZero_FindsTheArea(double from, double to)
    {
        // a range narrower than about 1e-5 of x is left out: there a jump is refused, although it has an area
        var random = new Random(1);
        for (var i = 0; i < 50; i++)
        {
            var jump = from + (0.05 + 0.9 * random.NextDouble()) * (to - from);

            var area = Integral.Between(x => x < jump ? 1 : 3, from, to);

            Assert.Equal(jump - from + 3 * (to - jump), area, 3e-10 * (to - from));
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Between_WhenATailFadesSlowly_AnswersUpToOneOverXToTheOnePointOne(double unit)
    {
        // 1 / x^p from 1 has the area 1 / (p - 1). What is left past the last point has to be below 1e-10 of that
        double Tail(double power) => Integral.Between(x => Math.Pow(x / unit, -power), unit, Infinity) / unit;

        Assert.Equal(10, Tail(1.1), 1e-8);
        Assert.Equal(1 / 0.09, Tail(1.09), 1e-8);

        // these have areas too, of 14.3 and 20, but too much of them lies further out than 1e137
        Assert.Throws<CalculationException>(() => Tail(1.07));
        Assert.Throws<CalculationException>(() => Tail(1.05));
        Assert.Throws<CalculationException>(() => Tail(1));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Between_WhenFGrowsWithoutLimitAtAnEnd_NeedsThatEndAtZero(double unit)
    {
        // 1 / x^p from 0 to 1 has the area 1 / (1 - p)
        double FromZero(double power) => Integral.Between(x => Math.Pow(x / unit, -power), 0, unit) / unit;

        Assert.Equal(20, FromZero(0.95), 1e-7);
        Assert.Throws<CalculationException>(() => FromZero(0.97));
        Assert.Throws<CalculationException>(() => FromZero(1));

        // the same curve with its steep end at 1. Doubles there are 1e-16 apart, so its last 1e-8 is out of reach
        double FromOne(double power) => Integral.Between(x => Math.Pow(x / unit - 1, -power), unit, 2 * unit) / unit;

        Assert.Equal(1.25, FromOne(0.2), 1e-9);
        var error = Assert.Throws<CalculationException>(() => FromOne(0.5));
        Assert.Contains("shift x to put this end at 0", error.Message);
    }

    [Fact]
    public void Between_WhenAWaveRepeatsOften_AnswersUntilItNeedsTooManyStrips()
    {
        // sin^2 is 1/2 on average. A repeat needs about 40 strips, and there can be 100,000
        double Wave(int repeats) => Integral.Between(x => double.SinPi(repeats * x) * double.SinPi(repeats * x), 0, 1);

        Assert.Equal(0.5, Wave(500), 1e-10);

        var error = Assert.Throws<CalculationException>(() => Wave(10_000));
        Assert.Contains("change too often", error.Message);
    }

    [Fact]
    public void Between_WhenThereIsNoArea_Throws()
    {
        // each of these is infinite, or has no value in part of the range
        (string Name, Func<double, double> F, double From, double To)[] curves =
        [
            ("1 / x", x => 1 / x, 1, Infinity),
            ("1 / x", x => 1 / x, 0, 1),
            ("1 / root(x)", x => 1 / Math.Sqrt(x), 1, Infinity),
            ("1", _ => 1, 0, Infinity),
            ("x", x => x, -Infinity, Infinity),
            ("x / (1 + x^2)", x => x / (1 + x * x), -Infinity, Infinity),
            ("1 / (x * log(x))", x => 1 / (x * Math.Log(x)), 2, Infinity),
            ("1 / (x - 1/3)^2", x => Math.Pow(x - 1 / 3.0, -2), 0, 1),
            ("root(x)", Math.Sqrt, -1, 1)
        ];

        foreach (var (name, f, from, to) in curves)
            foreach (var unit in Units)
            {
                // Record and not Throws, to name the curve that got a number
                var error = Record.Exception(() => Integral.Between(x => unit * f(x / unit), from * unit, to * unit));

                Assert.True(error is CalculationException, $"{name} in units of {unit} has no area, but gave: {error}");
            }
    }
}
