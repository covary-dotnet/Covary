using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>Integrals with an end that is infinite, or where the function is.</summary>
public class OpenIntegralTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Between_WhenAnEndIsInfinite_MatchesHandWorkedArea()
    {
        // -1/x has slope 1/x^2, so the area from 1 on is 0 - (-1) = 1. exp(x) is its own slope, so up to 0 it is 1
        Assert.Equal(1, Integral.Between(x => 1 / (x * x), 1, Infinity), 1e-10);
        Assert.Equal(1, Integral.Between(Math.Exp, -Infinity, 0), 1e-10);
        Assert.Equal(-1, Integral.Between(Math.Exp, 0, -Infinity), 1e-10);
    }

    [Fact]
    public void Between_WhenBothEndsAreInfinite_MatchesClosedForms()
    {
        Assert.Equal(Math.Sqrt(Math.PI), Integral.Between(x => Math.Exp(-x * x), -Infinity, Infinity), 2e-10);
        Assert.Equal(-Math.Sqrt(Math.PI), Integral.Between(x => Math.Exp(-x * x), Infinity, -Infinity), 2e-10);

        // atan(x) has slope 1 / (1 + x^2), and goes from -pi / 2 to pi / 2
        Assert.Equal(Math.PI, Integral.Between(x => 1 / (1 + x * x), -Infinity, Infinity), 4e-10);

        // areas that cancel
        Assert.Equal(0, Integral.Between(x => x * Math.Exp(-x * x), -Infinity, Infinity), 1e-10);
    }

    [Fact]
    public void Between_WhenFunctionIsInfiniteAtAnEnd_MatchesHandWorkedArea()
    {
        // 2 * root(x) has slope 1 / root(x), and x * log(x) - x has slope log(x)
        Assert.Equal(2, Integral.Between(x => 1 / Math.Sqrt(x), 0, 1), 2e-10);
        Assert.Equal(-2, Integral.Between(x => 1 / Math.Sqrt(x), 1, 0), 2e-10);
        Assert.Equal(-1, Integral.Between(Math.Log, 0, 1), 1e-10);
        Assert.Equal(-1, Integral.Between(x => Math.Log(1 - x), 0, 1), 1e-10);

        // infinite at one end, and the other end is infinite. This is the gamma function at 1/2
        var area = Integral.Between(x => Math.Exp(-x) / Math.Sqrt(x), 0, Infinity);
        Assert.Equal(Math.Sqrt(Math.PI), area, 2e-10);
    }

    [Fact]
    public void Between_WhenFunctionHasNoValueAtAnEnd_UsesThePointsBesideIt()
    {
        // 0 / 0 at 0. The expected value is from Python's mpmath, worked out to 30 digits
        Assert.Equal(0.946083070367183015, Integral.Between(x => Math.Sin(x) / x, 0, 1), 1e-10);
    }

    [Fact]
    public void Between_WhenFormulaOverflowsFarOut_UsesThePointsBeforeThat()
    {
        // the gamma function at 8 is 7!. From x = 1e44 on, x^7 is infinity and exp(-x) is 0, and their product is NaN
        Assert.Equal(5040, Integral.Between(x => Math.Pow(x, 7) * Math.Exp(-x), 0, Infinity), 5e-7);

        // from Planck's law of radiation. Below 1e-16, exp(x) - 1 rounds to 0
        var planck = Integral.Between(x => x / (Math.Exp(x) - 1), 0, Infinity);
        Assert.Equal(Math.PI * Math.PI / 6, planck, 1e-10);

        // the slope of e^x / (1 + e^x), which goes from 0 to 1. Above 709 it is infinity / infinity
        var logistic = Integral.Between(x => Math.Exp(x) / Math.Pow(1 + Math.Exp(x), 2), -Infinity, Infinity);
        Assert.Equal(1, logistic, 1e-10);
    }

    [Theory]
    [InlineData(1e-30)]
    [InlineData(1e-9)]
    [InlineData(1e9)]
    [InlineData(1e30)]
    public void Between_WhenUnitsChange_FindsTheSameArea(double scale)
    {
        Assert.Equal(1, Integral.Between(x => Math.Exp(-x / scale) / scale, 0, Infinity), 1e-10);
        Assert.Equal(1, Integral.Between(x => 0.5 / Math.Sqrt(x * scale), 0, scale), 1e-10);
    }

    [Fact]
    public void Between_WhenBellIsAnywhereNearZero_FindsItsArea()
    {
        var random = new Random(1);
        for (var i = 0; i < 10; i++)
        {
            var mean = random.NextDouble() * 200 - 100;
            var spread = 0.5 + random.NextDouble() * 10;
            var area = Integral.Between(
                x => Math.Exp(-Math.Pow((x - mean) / spread, 2) / 2), -Infinity, Infinity);

            Assert.Equal(1, area / (spread * Math.Sqrt(2 * Math.PI)), 1e-9);
        }
    }

    [Fact]
    public void Between_WhenOneBellIsFarFromAnother_FindsBoth()
    {
        // each has an area of root(2 * pi)
        var area = Integral.Between(
            x => Math.Exp(-x * x / 2) + Math.Exp(-(x - 100) * (x - 100) / 2), -Infinity, Infinity);

        Assert.Equal(2 * Math.Sqrt(2 * Math.PI), area, 1e-9);
    }

    [Fact]
    public void Between_WhenFunctionJumpsInAnInfiniteRange_FindsTheArea()
    {
        // an exponential distribution that starts at 2
        var area = Integral.Between(x => x < 2 ? 0 : Math.Exp(2 - x), -Infinity, Infinity);

        Assert.Equal(1, area, 1e-10);
    }

    [Fact]
    public void Between_WhenAreaTowardsInfinityIsInfinite_ThrowsCalculationException()
    {
        // log(x) has slope 1/x and grows for ever
        var error = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / x, 1, Infinity));
        Assert.Contains("does not converge towards", error.Message);

        Assert.Throws<CalculationException>(() => Integral.Between(_ => 1, -Infinity, Infinity));

        // x^6 is not infinity at the last point, 1e137, but its area is
        var growing = Assert.Throws<CalculationException>(() => Integral.Between(x => Math.Pow(x, 6), 0, Infinity));
        Assert.Contains("does not converge towards", growing.Message);

        // the heights are close to the largest double on both sides, and would add up to infinity - infinity
        Assert.Throws<CalculationException>(() => Integral.Between(x => x * x * x, -Infinity, Infinity));
    }

    [Fact]
    public void Between_WhenAreaNearAnEndIsInfinite_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / x, 0, 1));
        Assert.Contains("does not converge near 0", error.Message);

        Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / (x * x), 0, Infinity));
    }

    [Fact]
    public void Between_WhenFunctionHasNoValueInPartOfTheRange_ThrowsCalculationException()
    {
        // a root of a negative number below 0.1, and a power of one above 1000
        Assert.Throws<CalculationException>(() => Integral.Between(x => Math.Sqrt(x - 0.1), 0, 1));
        Assert.Throws<CalculationException>(() => Integral.Between(x => Math.Pow(1000 - x, 8.5), 0, Infinity));

        // e^1000 at the start, which is infinity as a double, and almost 0 just above 1
        Assert.Throws<CalculationException>(() => Integral.Between(x => Math.Exp(-1 / (x - 1)), 0.999, 2));
    }

    [Fact]
    public void Between_WhenDoublesAreTooFarApartAtTheEnd_SaysToShiftIt()
    {
        // doubles stop 1e-16 short of 1, and 1 / root(1 - x) has an area of 2e-8 past that
        var error = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / Math.Sqrt(1 - x), 0, 1));

        Assert.Contains("shift x to put this end at 0", error.Message);
    }

    [Fact]
    public void Between_WhenWavesFadeSlowly_ThrowsCalculationException()
    {
        // the area is pi / 2, but it needs about 1e10 waves to settle to 10 digits
        var error = Assert.Throws<CalculationException>(
            () => Integral.Between(x => x == 0 ? 1 : Math.Sin(x) / x, 0, Infinity));

        Assert.Contains("did not converge", error.Message);
    }

    [Fact]
    public void Between_WhenPeakIsFarAway_ThrowsUntilTheRangeIsSplitThere()
    {
        double Bell(double x) => Math.Exp(-(x - 1500) * (x - 1500));

        // the first points are more than 100 apart there, and 30 from the peak a double already rounds to 0
        var error = Assert.Throws<CalculationException>(() => Integral.Between(Bell, -Infinity, Infinity));
        Assert.Contains("f is 0 at all the points tried", error.Message);

        var area = Integral.Between(Bell, -Infinity, 1500) + Integral.Between(Bell, 1500, Infinity);
        Assert.Equal(Math.Sqrt(Math.PI), area, 2e-10);
    }

    [Theory]
    [InlineData(0, Infinity, 0)]
    [InlineData(-300, Infinity, -300)]
    [InlineData(5000, -Infinity, 5000)]
    [InlineData(-Infinity, Infinity, 0)]
    public void Between_WhenAnEndIsInfinite_HasGapsOfATenthOfTheDistanceFromTheStart(
        double from, double to, double start)
    {
        var distances = new List<double>();
        Integral.Between(x =>
        {
            distances.Add(x - start);
            return Math.Exp(-Math.Abs(x - start));
        }, from, to);

        // on one side only, because two points on either side of 0 can be just as far from it
        var points = distances.Select(distance => to > 0 ? distance : -distance)
            .Distinct().Where(distance => distance is > 1 and < 1000).Order().ToArray();
        var gaps = points.Zip(points.Skip(1), (near, far) => (far - near) / far);

        Assert.InRange(gaps.Max(), 0.08, 0.1);
    }

    [Fact]
    public void Between_WhenBothEndsAreInfinite_HasGapsOfTwoHundredthsNearZero()
    {
        var points = new List<double>();
        Integral.Between(x =>
        {
            points.Add(x);
            return 1 / (1 + x * x);
        }, -Infinity, Infinity);

        var near = points.Where(x => Math.Abs(x) < 0.1).Distinct().Order().ToArray();
        Assert.InRange(near.Zip(near.Skip(1), (left, right) => right - left).Max(), 0.015, 0.022);
    }

    [Fact]
    public void Between_WhenPeakIsATenthOfItsDistanceWide_FindsItFromAnyStart()
    {
        // a decay at the start and a peak further out, each with an area of 1
        var random = new Random(1);
        for (var i = 0; i < 50; i++)
        {
            var start = random.NextDouble() * 2000 - 1000;
            var distance = Math.Pow(10, 1 + 2 * random.NextDouble());
            var direction = i % 2 == 0 ? 1 : -1;
            var area = Integral.Between(
                x => Math.Exp(-Math.Abs(x - start)) + Bell(x, start + direction * distance, distance / 10),
                start,
                direction * Infinity);

            // the bell starts 10 deviations before its middle, so nothing of it is lost at the start
            Assert.Equal(direction * 2, area, 1e-9);
        }
    }

    [Fact]
    public void Between_WhenPeakIsNarrowForItsDistanceFromTheStart_NeedsASplit()
    {
        // a decay from -300 on, and a normal density around 0, each with an area of 1. The first points beside the
        // peak are -7.96 and 10.31, where the density is below 1e-13
        double F(double x) => Math.Exp(-(x + 300)) + Bell(x, 0, 1);

        Assert.Equal(1, Integral.Between(F, -300, Infinity), 1e-9);
        Assert.Equal(2, Integral.Between(F, -300, 0) + Integral.Between(F, 0, Infinity), 1e-9);
    }

    [Fact]
    public void Between_WhenFunctionIsInfiniteInsideAnInfiniteRange_NamesThePoint()
    {
        var error = Assert.Throws<CalculationException>(
            () => Integral.Between(x => 1 / ((x - 1) * (x - 1)), -Infinity, Infinity));
        Assert.Matches("near (0.99999|1.00000)", error.Message);

        var atZero = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / x, -Infinity, Infinity));
        Assert.Contains("f(0)", atZero.Message);
    }

    [Fact]
    public void Between_WhenEndsAreEqual_IsZero()
    {
        Assert.Equal(0, Integral.Between(Math.Exp, 2, 2));
        Assert.Equal(0, Integral.Between(x => Math.Exp(-x), Infinity, Infinity));
    }

    private static double Bell(double x, double mean, double deviation) =>
        Math.Exp(-Math.Pow((x - mean) / deviation, 2) / 2) / (deviation * Math.Sqrt(2 * Math.PI));
}
