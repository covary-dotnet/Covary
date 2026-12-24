using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class MinimumTests
{
    [Fact]
    public void Between_WhenFunctionIsAParabola_FindsItsLowestPoint()
    {
        // x^2 - 4x + 7 = (x - 2)^2 + 3 is lowest at 2. The order of the ends does not matter
        Assert.Equal(2, Minimum.Between(x => x * x - 4 * x + 7, 0, 5).Position, 1e-7);
        Assert.Equal(2, Minimum.Between(x => x * x - 4 * x + 7, 5, 0).Position, 1e-7);
    }

    [Fact]
    public void Between_WhenGivenWorkedExample_GivesThePositionAndTheValueThere()
    {
        // the cosine is lowest at pi, where it is -1
        var (position, value) = Minimum.Between(Math.Cos, 0, 6);
        Assert.Equal(Math.PI, position, 1e-7);
        Assert.Equal(-1, value, 1e-14);

        // turned upside down, its lowest point is the highest of the sine: 1 at pi / 2
        var top = Minimum.Between(x => -Math.Sin(x), 0, 3);
        Assert.Equal(Math.PI / 2, top.Position, 1e-7);
        Assert.Equal(1, -top.Value, 1e-14);
    }

    [Fact]
    public void Between_WhenFirstTrialsAreWorkedByHand_FollowsTheGoldenRatio()
    {
        // share = (3 - root(5)) / 2 = 0.381966. For (x - 0.3)^2 from 0 to 1, the first point is the share itself
        // the longer part is on the right:      0.381966 + share * 0.618034 = 0.618034, which is higher, so a new end
        // now it is on the left, from 0.381966: 0.381966 - share * 0.381966 = 0.236068, which is lower
        var trials = new List<double>();

        Minimum.Between(x =>
        {
            trials.Add(x);
            return (x - 0.3) * (x - 0.3);
        }, 0, 1);

        Assert.Equal([0.381966, 0.618034, 0.236068], trials.Take(3).Select(x => Math.Round(x, 6)));
    }

    [Fact]
    public void Between_WhenNoSimpleFormulaGivesTheMinimum_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, worked out to 30 digits as the root of the derivative
        Assert.Equal(4.49340945790906418, Minimum.Between(x => Math.Sin(x) / x, 2, 7).Position, 1e-7);
        Assert.Equal(-0.351733711249195826, Minimum.Between(x => x * x + Math.Exp(x), -10, 10).Position, 1e-7);

        Assert.Equal(-0.217233628211221657, Minimum.Between(x => Math.Sin(x) / x, 2, 7).Value, 1e-14);
        Assert.Equal(0.827184026127524318, Minimum.Between(x => x * x + Math.Exp(x), -10, 10).Value, 1e-14);
    }

    [Fact]
    public void Between_WhenGivenRandomParabolas_IsWithinTheErrorThatRoundingAllows()
    {
        // h + c * (x - m)^2 cannot be told from h once c * (x - m)^2 is below about h * 2e-16
        // so x can be out by root(2e-16 * h / c). Allow a few times that
        var random = new Random(1);

        for (var i = 0; i < 1000; i++)
        {
            var middle = random.NextDouble() * 200 - 100;
            var height = Math.Pow(10, random.NextDouble() * 6);
            var curvature = Math.Pow(10, random.NextDouble() * 4 - 2);

            double Parabola(double x) => height + curvature * (x - middle) * (x - middle);

            var lowest = Minimum.Between(Parabola, -150, 120);

            Assert.Equal(middle, lowest.Position, 4 * Math.Sqrt(2.2e-16 * height / curvature) + 1e-12);
            Assert.Equal(Parabola(lowest.Position), lowest.Value);
        }
    }

    [Fact]
    public void Between_WhenRangeIsVeryWideOrTiny_StillFindsTheMinimum()
    {
        Assert.Equal(0.3, Minimum.Between(x => 1 + (x - 0.3) * (x - 0.3), 0, 1e12).Position, 1e-7);
        Assert.Equal(0.3, Minimum.Between(x => 1 + (x - 0.3) * (x - 0.3), -1e100, 1e100).Position, 1e-7);
        Assert.Equal(0, Minimum.Between(Math.Abs, 0, 1e-309).Position);
    }

    [Fact]
    public void Between_WhenNoDoubleIsLeftAmongTheTiniest_Stops()
    {
        // doubles near 5e-308 are only 2 of the smallest double apart, so 0.38 of that gap rounds up to 1 of it
        // that is halfway, which can round to the end again and again
        var calls = 0;

        var lowest = Minimum.Between(x => ++calls < 10_000 ? Math.Abs(x - 5e-308) : double.NaN, 0, 1).Position;

        Assert.Equal(5e-308, lowest);
    }

    [Fact]
    public void Between_WhenAnEndIsLowest_ReturnsExactlyThatEnd()
    {
        Assert.Equal((1, 3), Minimum.Between(x => 3 * x, 1, 2));
        Assert.Equal((2, -6), Minimum.Between(x => -3 * x, 1, 2));
        Assert.Equal((0, 0), Minimum.Between(Math.Sqrt, 0, 1));
    }

    [Fact]
    public void Between_WhenLowestPointIsACorner_FindsItToAlmostEveryDigit()
    {
        // |x - 1| is not flat at its minimum, so nothing is lost there
        Assert.Equal(1, Minimum.Between(x => Math.Abs(x - 1), -3, 2).Position, 1e-14);
    }

    [Fact]
    public void Between_WhenThereAreSeveralValleys_FindsTheBottomOfOne()
    {
        // (x^2 - 1)^2 + x / 10 has valleys near -1 and 1, and the slope 4x * (x^2 - 1) + 1/10 is 0 at the bottom
        var bottom = Minimum.Between(x => (x * x - 1) * (x * x - 1) + x / 10, -2, 3).Position;

        Assert.Equal(0, 4 * bottom * (bottom * bottom - 1) + 0.1, 1e-6);
        Assert.True(Math.Abs(bottom) > 0.9); // the slope is also 0 at the top of the hill, near 0
    }

    [Fact]
    public void Between_WhenBottomIsFlat_FindsAPointOfIt()
    {
        Assert.InRange(Minimum.Between(x => Math.Max(1, Math.Abs(x)), -5, 4).Position, -1, 1);
        Assert.InRange(Minimum.Between(_ => 7, 2, 3).Position, 2, 3);
    }

    [Fact]
    public void Between_WhenBothEndsAreTheSame_ReturnsThatPoint()
    {
        Assert.Equal((3, 9), Minimum.Between(x => x * x, 3, 3));
        Assert.Equal((0, 0), Minimum.Between(x => x * x, 0, 0));
    }

    [Fact]
    public void Between_WhenFunctionIsOnlyInfiniteAtAFarEnd_FindsTheMinimum()
    {
        // x - log(x) is infinite at 0, but the search never comes near it. The slope 1 - 1 / x is 0 at 1
        Assert.Equal(1, Minimum.Between(x => x - Math.Log(x), 0, 5).Position, 1e-7);
    }

    [Fact]
    public void Between_WhenFunctionIsNotFinite_ThrowsCalculationException()
    {
        // log(x) falls without limit towards 0
        var error = Assert.Throws<CalculationException>(() => Minimum.Between(Math.Log, 0, 1));
        Assert.Contains("f(0) is", error.Message);

        Assert.Throws<CalculationException>(() => Minimum.Between(_ => double.NaN, 0, 1));
        Assert.Throws<CalculationException>(() => Minimum.Between(_ => double.PositiveInfinity, 0, 1));
    }

    [Fact]
    public void Between_WhenArgumentsAreInvalid_Throws()
    {
        Assert.Throws<ArgumentNullException>("f", () => Minimum.Between(null!, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>("from", () => Minimum.Between(x => x, double.NaN, 1));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => Minimum.Between(x => x, 0, double.PositiveInfinity));
    }

    [Fact]
    public async Task Between_WhenTheRangeIsWiderThanADouble_ThrowsAndDoesNotHang()
    {
        // 2e308 is infinity, and infinity - infinity is NaN, where this function still has a value
        var search = Task.Run(() => Minimum.Between(x => x > 0 ? 1 : 0, -1e308, 1e308));

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(
            "to", () => search.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
    }
}
