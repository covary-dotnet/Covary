using Covary.Numerics.Algebra;
using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Algebra;

public class RootTests
{
    [Fact]
    public void Between_WhenFunctionIsASquareMinusTwo_FindsRootTwo()
    {
        // 1^2 - 2 is below 0 and 2^2 - 2 is above it, so root(2) is in between. The order of the ends does not matter
        Assert.Equal(Math.Sqrt(2), Root.Between(x => x * x - 2, 1, 2), 1e-15);
        Assert.Equal(Math.Sqrt(2), Root.Between(x => x * x - 2, 2, 1), 1e-15);
    }

    [Fact]
    public void Between_WhenNoSimpleFormulaGivesTheRoot_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, worked out to 30 digits
        Assert.Equal(0.739085133215160642, Root.Between(x => Math.Cos(x) - x, 0, 1), 1e-15);
        Assert.Equal(2.09455148154232659, Root.Between(x => x * x * x - 2 * x - 5, 0, 1000), 1e-15);
    }

    [Fact]
    public void Between_WhenRootIsTiny_KeepsItsDigits()
    {
        // e^(1e20 * x) = 2 at x = log(2) / 1e20
        var root = Root.Between(x => Math.Exp(1e20 * x) - 2, 0, 1e-18);

        Assert.Equal(1, root / (Math.Log(2) / 1e20), 1e-15);
    }

    [Fact]
    public void Between_WhenAnEndIsARoot_ReturnsIt()
    {
        Assert.Equal(1, Root.Between(x => x - 1, 1, 2));
        Assert.Equal(1, Root.Between(x => 1 - x, 0, 1));
    }

    [Fact]
    public void Between_WhenThereAreSeveralRoots_FindsOneOfThem()
    {
        var root = Root.Between(x => (x - 1) * (x - 2) * (x - 3), 0, 5);

        Assert.Contains(Math.Round(root, 12), new double[] { 1, 2, 3 });
    }

    [Fact]
    public void Between_WhenCurveIsVerticalAtItsRoot_DoesNotMistakeItForAJump()
    {
        // no double is exactly root(2), and the cube root turns the 4e-16 that is left into 8e-6
        Assert.Equal(Math.Sqrt(2), Root.Between(x => Math.Cbrt(x * x - 2), 1, 2), 1e-15);

        // steep below the root only, which leaves about -0.04 there. That is a small share of the -1e14 at 1
        Assert.Equal(Math.Sqrt(2), Root.Between(x => (x * x - 2) * (x * x < 2 ? 1e14 : 1), 1, 2), 1e-15);
    }

    [Fact]
    public void Between_WhenBothEndsAreFlat_DoesNotMistakeTheRootForAJump()
    {
        // the slope of two bells added up, one at 0 and one at 1 that is twice as high. It is 0 at the maximum
        // at both ends it is below 1e-16, which is less than the rounding at the maximum
        // the expected value is from Python's mpmath, worked out to 30 digits
        static double Bell(double x) => Math.Exp(-x * x / 2);

        var maximum = Root.Between(x => -(x * Bell(x) + 2 * (x - 1) * Bell(x - 1)), -10, 10);

        Assert.Equal(0.712007673758504364, maximum, 1e-15);
    }

    [Fact]
    public void Between_WhenBothEndsHaveTheSameSign_ThrowsArgumentException()
    {
        // x^2 - 1 has two roots between -2 and 3, and is above 0 at both ends
        var error = Assert.Throws<ArgumentException>("f", () => Root.Between(x => x * x - 1, -2, 3));

        Assert.Contains("f(-2) is 3 and f(3) is 8", error.Message);
    }

    [Fact]
    public void Between_WhenFunctionJumpsOverZero_SaysWhere()
    {
        // floor(x) - 0.5 goes from -0.5 to 0.5 at 1, and tan(x) from very large to very negative at pi / 2
        var step = Assert.Throws<CalculationException>(() => Root.Between(x => Math.Floor(x) - 0.5, 0, 1.7));
        Assert.Contains("jumps over 0 near 1,", step.Message);

        var tan = Assert.Throws<CalculationException>(() => Root.Between(Math.Tan, 1, 2));
        Assert.Contains("jumps over 0 near 1.570796", tan.Message);

        // from -1 to 1 at x = 1, where the line itself goes up to 100
        Assert.Throws<CalculationException>(() => Root.Between(x => 100 * (x - 1) + (x < 1 ? -1 : 1), 0, 2));
    }

    [Fact]
    public void Between_ForManyLinesWithAndWithoutAJump_TellsThemApart()
    {
        // m * (x - root), and the same line with a jump at the root that is 1/100 to 10 times as high as the whole line
        var random = new Random(1);
        double PowerOf10(double lowest, double highest) =>
            Math.Pow(10, lowest + (highest - lowest) * random.NextDouble());

        for (var trial = 0; trial < 2000; trial++)
        {
            var root = (trial % 2 == 0 ? 1 : -1) * PowerOf10(-6, 6);
            var m = PowerOf10(-6, 6);
            var (from, to) = (root - PowerOf10(-2, 3) * Math.Abs(root), root + PowerOf10(-2, 3) * Math.Abs(root));
            var jump = m * (to - from) * PowerOf10(-2, 1);
            var below = random.NextDouble() * jump;

            Assert.Equal(1, Root.Between(x => m * (x - root), from, to) / root, 1e-15);
            Assert.Equal(1, Root.Between(x => Math.Cbrt(m * (x - root)), from, to) / root, 1e-15);
            Assert.Throws<CalculationException>(
                () => Root.Between(x => m * (x - root) + (x < root ? -below : jump - below), from, to));
        }
    }

    [Theory]
    [InlineData(0, 1e6)]
    [InlineData(1e3, 0)]
    [InlineData(1e6, 3.5)]
    public void Between_WhenRoundingMakesStairs_DoesNotMistakeThemForJumps(double large, double expected)
    {
        // x + 1e6 only changes when x moves by 1e-10, so f has the same value for thousands of doubles in a row
        Assert.Equal(expected, Root.Between(x => x + large - (large + expected), -5, 2e6), 1e-9);
        Assert.Equal(expected, Root.Between(x => Math.Cbrt(x + large - (large + expected)), -5, 2e6), 1e-9);
    }

    [Fact]
    public void Between_WhenRoundingMakesStairsAtZero_DoesNotMistakeThemForJumps()
    {
        // 0.6 + 0.3 - 0.9 is -1e-16 in doubles, and the cube root makes 5e-6 of it
        Assert.Equal(0, Root.Between(x => x + 0.6 + 0.3 - 0.9, -1, 2), 1e-15);
        Assert.Equal(0, Root.Between(x => Math.Cbrt(x + 0.6 + 0.3 - 0.9), -1, 2), 1e-15);
    }

    [Fact]
    public void Between_WhenCurveLevelsOffAtZero_DoesNotMistakeRoundingForAJump()
    {
        // 30% of a mixture lies around 0 and 70% around 100. Between them the share below x is 0.3, and f would be 0,
        // but in doubles 0.3 - 0.1 - 0.2 is -3e-17
        var (near, far) = (Normal.FromVariance(0, 1), Normal.FromVariance(100, 1));
        double F(double x) => 0.3 * near.CumulativeProbability(x) + 0.7 * far.CumulativeProbability(x) - 0.1 - 0.2;

        var root = Root.Between(F, -10, 110);

        Assert.InRange(root, 8, 92);
        Assert.Equal(0, F(root), 1e-16);
        Assert.InRange(Root.Between(x => F(-x), -110, 10), -92, -8);
    }

    [Fact]
    public void Between_WhenCurveIsFlatAtItsRoot_DoesNotMistakeRoundingForAJump()
    {
        // (x - a)^3 multiplied out is only rounding within about 1e-5 of a
        var random = new Random(1);
        for (var trial = 0; trial < 1000; trial++)
        {
            var a = 1 + random.NextDouble();

            var root = Root.Between(x => x * x * x - 3 * a * x * x + 3 * a * a * x - a * a * a, a - 0.003, a + 0.002);

            Assert.Equal(a, root, 1e-4);
            Assert.Equal(-a, Root.Between(
                x => x * x * x + 3 * a * x * x + 3 * a * a * x + a * a * a, -a - 0.002, -a + 0.003), 1e-4);
        }
    }

    [Fact]
    public void Between_WhenAJumpIsSmallForTheRange_CountsItAsARoot()
    {
        // the line goes up to 999, so within 0.999 of 0 on both sides is close enough
        static double Line(double x, double jump) => x - 1 + (x < 1 ? -jump : jump) / 2;

        Assert.Equal(1, Root.Between(x => Line(x, 1.9), 0, 1000), 1e-15);
        Assert.Throws<CalculationException>(() => Root.Between(x => Line(x, 2.1), 0, 1000));
    }

    [Fact]
    public void Between_WhenPartOfFIsAFloat_FindsTheRoot()
    {
        // a float has 7 digits, so cos(a * x) goes down in steps of 6e-8 while x beside it moves on smoothly
        for (var i = 0; i < 1000; i++)
        {
            var a = 0.5 + i / 400.0;

            var root = Root.Between(x => x - (float)Math.Cos(a * x), 0, 1);

            Assert.Equal(Math.Cos(a * root), root, 1e-7);
        }

        // x = e^-x at the omega constant
        Assert.Equal(0.567143290409783873, Root.Between(x => x - MathF.Exp(-(float)x), 0, 1), 1e-7);
    }

    [Theory]
    [InlineData(1e2)]
    [InlineData(1e5)]
    [InlineData(1e7)]
    public void Between_WhenLargeSumsCancel_AgreesWithTheExactRoot(double largest)
    {
        // a + b + x - c - d is 0 at x = c + d - a - b, which decimal gives exactly. Half of the roots are at 0, where
        // rounding is far larger than x. Each sum is also multiplied by a curve, which only its root at 0 leaves alone
        var random = new Random(1);
        decimal Cents() => Math.Round((decimal)(largest * random.NextDouble()), 2);

        for (var trial = 0; trial < 1000; trial++)
        {
            var (a, b, c) = (Cents(), Cents(), Cents());
            var expected = trial % 2 == 0 ? 0 : random.Next(-99, 100) / 100m;
            var d = a + b + expected - c;
            double Sum(double x) => (double)a + (double)b + x - (double)c - (double)d;

            Assert.Equal((double)expected, Root.Between(Sum, -1, 2), 1e-14 * largest);
            Assert.Equal((double)expected, Root.Between(x => Sum(x) * (1 + x / 20), -1, 2), 1e-14 * largest);
        }
    }

    [Fact]
    public void Between_WhenRootIsNextToAnEnd_FindsIt()
    {
        // 1.4142135623730949 is the last double below root(2)
        Assert.Equal(Math.Sqrt(2), Root.Between(x => Math.Cbrt(x * x - 2), 1.4142135623730949, 1e3), 1e-15);
        Assert.Equal(-Math.Sqrt(2), Root.Between(x => Math.Cbrt(x * x - 2), -1e3, -1.4142135623730949), 1e-15);
    }

    [Fact]
    public void Between_WhenFunctionIsInfiniteOnOneSideOnly_ThrowsCalculationException()
    {
        // below 0.3 this is always -1, and just above it 1 / (x - 0.3) is enormous, so it never comes near 0
        var error = Assert.Throws<CalculationException>(
            () => Root.Between(x => x <= 0.3 ? -1 : 1 / (x - 0.3), 0, 1));

        Assert.Contains("jumps over 0 near 0.3", error.Message);
    }

    [Fact]
    public void Between_WhenAnEndIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("from", () => Root.Between(x => x, double.NegativeInfinity, 1));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => Root.Between(x => x, -1, double.NaN));
    }
}
