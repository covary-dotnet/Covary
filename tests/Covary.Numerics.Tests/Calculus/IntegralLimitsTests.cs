using Covary.Numerics.Calculus;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>Integral.Between along rows of functions with a known area, and both sides of what it accepts.</summary>
public class IntegralLimitsTests
{
    private const double Infinity = double.PositiveInfinity;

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
    [InlineData(2020, 2021)]
    [InlineData(-739_001, -739_000)]
    [InlineData(739_000, 739_001)] // a day, counted from the year 1
    [InlineData(1.7e9, 1.7e9 + 1)]
    [InlineData(1e12, 1e12 + 1)]
    [InlineData(1e-6, 1e-6 + 1e-15)]
    public void Between_WhenAStepIsAnywhereInARangeFarFromZero_FindsTheArea(double from, double to)
    {
        // doubles are 1e-10 apart at 739000, and 1e-4 at 1e12. A jump may be off by 2 of these gaps times its height
        var gap = Math.BitIncrement(Math.Abs(to)) - Math.Abs(to);
        var random = new Random(1);
        for (var i = 0; i < 50; i++)
        {
            var jump = from + (0.05 + 0.9 * random.NextDouble()) * (to - from);

            var up = Integral.Between(x => x < jump ? 1 : 3, from, to);
            var down = Integral.Between(x => x < jump ? 3 : 1, to, from);

            var tolerance = 3e-10 * (to - from) + 2 * gap * 2;
            Assert.Equal(jump - from + 3 * (to - jump), up, tolerance);
            Assert.Equal(-(3 * (jump - from) + to - jump), down, tolerance);
        }
    }

    [Fact]
    public void Between_WhenOnlyALittleOfARangeCounts_FindsItToTheGapBetweenDoubles()
    {
        // the last thousandth of 2020, where doubles are 2e-13 apart
        Assert.Equal(0.001, Integral.Between(y => y < 2020.999 ? 0 : 1, 2020, 2021), 1e-12);

        // the first 0.001 of a range that ends where doubles are 2e-6 apart, though they are 2e-19 apart at the jump
        Assert.Equal(0.001, Integral.Between(x => x < 0.001 ? 1 : 0, 0, 1e10), 1e-12);
    }

    [Theory]
    [InlineData(2020)]
    [InlineData(739_000)]
    [InlineData(1.7e9)]
    public void Between_WhenACurveIsFarFromZero_FindsTheAreaToTheGapBetweenDoubles(double start)
    {
        // s goes from 0 to 1. Three steps, a sawtooth, a line, a corner and two sharp dips, with areas from triangles
        // and from s^(p + 1) / (p + 1), which has derivative s^p. The last jump is from 1 to 2, where the 1 is
        // cos^2 + sin^2
        (string Name, Func<double, double> F, double Area)[] curves =
        [
            ("floor(3.7s)", s => Math.Floor(3.7 * s), (1 + 2 + 3 * 0.7) / 3.7),
            ("3.7s - floor(3.7s)", s => 3.7 * s - Math.Floor(3.7 * s), (3 + 0.7 * 0.7) / 2 / 3.7),
            ("s", s => s, 0.5),
            ("|s - 0.3|", s => Math.Abs(s - 0.3), (0.09 + 0.49) / 2),
            ("root|s - 0.3|", s => Math.Sqrt(Math.Abs(s - 0.3)), 2.0 / 3 * (Math.Pow(0.3, 1.5) + Math.Pow(0.7, 1.5))),
            ("|s - 0.3|^0.2", s => Math.Pow(Math.Abs(s - 0.3), 0.2), (Math.Pow(0.3, 1.2) + Math.Pow(0.7, 1.2)) / 1.2),
            ("a climb, then a jump", s => s < 0.3 ? 1 + s : 0, 0.3 + 0.09 / 2),
            ("a jump, then a fall", s => s < 0.3 ? 0 : 2 - s, 2 * 0.7 - (1 - 0.09) / 2),
            ("a jump, with rounding", s => (s < 0.3 ? 0 : 1) + Math.Pow(Math.Cos(s), 2) + Math.Pow(Math.Sin(s), 2), 1.7)
        ];

        var gap = Math.BitIncrement(start) - start;
        foreach (var width in new[] { 3000 * gap, 1e6 * gap, 1 })
            foreach (var (name, f, area) in curves)
            {
                // none climbs and falls by more than 7 in all
                var share = Integral.Between(x => f((x - start) / width), start, start + width) / width;
                Assert.True(
                    Math.Abs(share - area) <= 3e-10 + 2 * 7 * gap / width,
                    $"{name} from {start}, {width} wide: {share:R} instead of {area:R}");
            }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(739_000)]
    [InlineData(1e12)]
    public void Between_WhenAGapBetweenDoublesIsOnePercentOfTheArea_Throws(double start)
    {
        // n gaps, half of them 1 high and half 3, have an area of 2n gaps. Moving the jump by 1 gap changes that by 2
        var gap = Math.BitIncrement(start) - start;
        double Area(int gaps) =>
            Integral.Between(x => x < start + gaps / 2 * gap ? 1 : 3, start, start + gaps * gap) / gap;

        Assert.Equal(400, Area(200), 4.0);
        var error = Assert.Throws<CalculationException>(() => Area(50));
        Assert.Contains("The rounding of x can move the area", error.Message);

        // 21 jumps, 47 gaps apart, are 4% of 1000 gaps with a height of 1/2, though each is only 0.2%
        error = Assert.Throws<CalculationException>(() => Integral.Between(
            x => Math.Floor((x - start) / gap / 47) % 2, start, start + 1000 * gap));
        Assert.Contains("The rounding of x can move the area", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2020)]
    [InlineData(739_000)]
    [InlineData(1.7e9)]
    [InlineData(1e12)]
    public void Between_WhenFGrowsWithoutLimitInsideTheRange_Throws(double start)
    {
        // 1 / |x|^p has no area from p = 1 on. 1 / root|x| has one, but at 739000 a gap of 1e-10 hides 1e-5 of it
        var random = new Random(1);
        foreach (var power in new[] { 0.5, 0.7, 1, 1.5, 2 })
            foreach (var width in new[] { 1, 30, 365.0 })
                for (var i = 0; i < 6; i++)
                {
                    // on a double, where f is 5 instead, or between two of them
                    var peak = start + (0.05 + 0.9 * random.NextDouble()) * width;
                    var beyond = i % 2 == 0 ? 0 : 0.4 * (Math.BitIncrement(peak) - peak);
                    double Peak(double x) =>
                        x - peak == beyond ? 5 : Math.Pow(Math.Abs(x - peak - beyond) / width, -power);

                    // alone, with one side turned down, and hidden by a jump that is a million high
                    Func<double, double> f = (i / 2) switch
                    {
                        0 => Peak,
                        1 => x => x < peak ? -Peak(x) : Peak(x),
                        _ => x => x < peak ? Peak(x) : 1e6 + Peak(x)
                    };

                    if (i >= 4 && power < 1) continue;
                    // a month upside down, so that the area is minus infinity
                    var sign = width == 30 ? -1 : 1;
                    var error = Record.Exception(() => Integral.Between(x => sign * f(x), start, start + width));
                    Assert.True(
                        error is CalculationException && error.Message.Contains("may grow without limit"),
                        $"{sign} / |x - {peak:R}|^{power}, case {i}, {width} wide: {error}");
                }
    }

    [Fact]
    public void Between_WhenAJumpIsBesideAnEnd_AsksForNoPointOutsideTheRange()
    {
        // doubles are 2^-33 apart here, and the jump is 1 to 30 of these gaps from an end
        var gap = Math.Pow(2, -33);
        for (var i = 1; i <= 30; i++)
            foreach (var jump in new[] { 739_000 + i * gap, 739_001 - i * gap })
            {
                double Step(double x) => x is < 739_000 or > 739_001 ? double.NaN : x < jump ? 1 : 3;
                Assert.Equal(jump - 739_000 + 3 * (739_001 - jump), Integral.Between(Step, 739_000, 739_001), 1e-9);
            }
    }

    [Fact]
    public void Between_WhenFGrowsWithoutLimitInAnOpenRangeFarFromZero_Throws()
    {
        // 1 / |x - c|^3 fades towards infinity, but has no area at c. x is worked out from another variable here, so
        // from close up f is a staircase, and each step looks like a jump
        const double c = 1e9 + 20;
        var error = Assert.Throws<CalculationException>(
            () => Integral.Between(x => x == c ? 0 : Math.Pow(Math.Abs(x - c), -3), 1e9, Infinity));
        Assert.Contains("near 1000000019.99", error.Message);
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
