using System.Globalization;
using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

public class DerivativeTests
{
    [Fact]
    public void At_WhenFunctionIsACube_MatchesHandWorkedSlope()
    {
        // x^3 has slope 3 * x^2, which is 3 * 4 = 12 at 2. Three steps remove the whole error, so this is exact
        Assert.Equal(12, Derivative.At(x => x * x * x, 2, largestStep: 1));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(100)]
    [InlineData(1e4)]
    [InlineData(1e6)]
    public void At_WhenXIsLarge_KeepsItsDigits(double x)
    {
        // sin bends just as much at 1e6 as at 1, so the same step suits both
        AssertRelative(Math.Cos(x), Derivative.At(Math.Sin, x, largestStep: 1));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1e-5)]
    [InlineData(1e-3)]
    [InlineData(1)]
    [InlineData(1e3)]
    [InlineData(1e6)]
    public void At_WhenXIsNearAnAsymptote_KeepsItsDigits(double x)
    {
        AssertRelative(-1 / (x * x), Derivative.At(value => 1 / value, x, largestStep: x / 2));
        AssertRelative(1 / x, Derivative.At(Math.Log, x, largestStep: x / 2));
    }

    [Fact]
    public void At_WhenTimeIsInSeconds_FollowsMicrosecondsAndNanoseconds()
    {
        // a charge that decays over a microsecond, and a wave that turns once every 6 nanoseconds
        var decay = Derivative.At(t => Math.Exp(-t / 1e-6), 1e-6, largestStep: 1e-6);
        var wave = Derivative.At(t => Math.Sin(1e9 * t), 1e-9, largestStep: 1e-9);

        AssertRelative(-1e6 / Math.E, decay);
        AssertRelative(1e9 * Math.Cos(1), wave);
    }

    [Theory]
    [InlineData(1000)] // about 160 waves
    [InlineData(1e-3)]
    public void At_WhenLargestStepIsFarFromIdeal_StillFindsTheSlope(double largestStep)
    {
        AssertRelative(Math.Cos(2), Derivative.At(Math.Sin, 2, largestStep));
    }

    [Fact]
    public void At_WhenFunctionIsFlat_ReturnsZero()
    {
        Assert.Equal(0, Derivative.At(_ => 7, 3, largestStep: 1));
        Assert.Equal(0, Derivative.At(x => x * x, 0, largestStep: 1));
        Assert.Equal(0, Derivative.At(Math.Sin, Math.PI / 2, largestStep: 1), 1e-12);

        // always 1, apart from rounding
        Assert.Equal(0, Derivative.At(x => Math.Pow(Math.Sin(x), 2) + Math.Pow(Math.Cos(x), 2), 2, largestStep: 1));
    }

    [Fact]
    public void At_WhenAConstantRoundsByAGapOrTwo_ReturnsZero()
    {
        // each of these is constant on paper, and off by at most two gaps between doubles
        for (var x = 0.5; x < 6; x += 0.01)
        {
            Assert.Equal(0, Derivative.At(u => Math.Pow(Math.Sin(u), 2) + Math.Pow(Math.Cos(u), 2), x, largestStep: 1));
            Assert.Equal(0, Derivative.At(u => Math.Exp(u) * Math.Exp(-u), x, largestStep: 1));
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void At_WhenFMovesByOneOrTwoGapsBetweenDoubles_ReturnsZero(int gaps)
    {
        Assert.Equal(0, Derivative.At(x => LineOfGaps(gaps, x), 0, largestStep: 1));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(10)]
    [InlineData(1000)]
    public void At_WhenFMovesByMoreGapsBetweenDoubles_SaysHowLargeAHiddenSlopeCanBe(int gaps)
    {
        var error = Assert.Throws<CalculationException>(
            () => Derivative.At(x => LineOfGaps(gaps, x), 0, largestStep: 1));
        // the message keeps 2 digits. Rounding can add 80 epsilons of f, which are 120 gaps here
        Assert.InRange(HiddenSlope(error) * 4096, 0.95 * gaps, 1.05 * (gaps + 121));
    }

    /// <summary>1.5 * 2^40 + slope * x, where largestStep = 1 moves f by a whole number of gaps, 2^-12 each.</summary>
    private static double LineOfGaps(int gaps, double x) => 1.5 * Math.Pow(2, 40) + gaps * x / 4096;

    [Fact]
    public void At_WhenRoundingHidesTheSlope_DoesNotGiveZero()
    {
        AssertDoesNotConverge(x => 1.7e12 + 0.001 * x, 0);
        AssertDoesNotConverge(x => 1e9 + 1e-6 * Math.Sin(x), 0);

        // always 1, but rounding moves it by 6 epsilons at 1.3, as a slope of 1e-15 would
        AssertDoesNotConverge(x => (x + 1) * (x + 1) - x * x - 2 * x, 1.3);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1)]
    [InlineData(1e3)]
    public void At_WhenFunctionIsFlatterThanAParabola_ReturnsZero(double unit)
    {
        // the derivative of u^n is n * u^(n - 1), which is 0 at 0, and so is that of any function of u^n
        for (var n = 3; n <= 60; n++) AssertZero(u => Math.Pow(u, n));

        for (var n = 3; n <= 11; n++)
        {
            AssertZero(u => 5 + Math.Pow(u, n));
            AssertZero(u => Math.Exp(-Math.Pow(u, n)));
            AssertZero(u => Math.Pow(Math.Sin(u), n));
            AssertZero(u => Math.Cos(Math.Pow(u, n)));
        }

        void AssertZero(Func<double, double> f) =>
            Assert.Equal(0, Derivative.At(x => f(x / unit), 0, largestStep: unit) * unit, 1e-7);
    }

    [Theory]
    [InlineData(1e-9)]
    [InlineData(1e-3)]
    [InlineData(1)]
    public void At_WhenAFlatFunctionIsTilted_IsNotTakenForFlat(double tilt)
    {
        // x^20 + tilt * x has the derivative tilt at 0, and tilt * |x| makes a corner there
        AssertRelative(tilt, Derivative.At(x => Math.Pow(x, 20) + tilt * x, 0, largestStep: 1));
        AssertDoesNotConverge(x => Math.Pow(x, 20) + tilt * Math.Abs(x), 0);
        AssertDoesNotConverge(x => Math.Exp(-Math.Pow(x, 8)) + tilt * Math.Abs(x), 0);
    }

    [Fact]
    public void At_WhenAFlatFunctionHasATinyCorner_IgnoresItOnlyBelowTheAccuracy()
    {
        // from 0 to 1/128 the slope of sin(x)^12 is 128^-11 = 6.6e-24, and 1e-7 of that is 6.6e-31
        Assert.Equal(0, Derivative.At(x => Math.Pow(Math.Sin(x), 12) + 1e-31 * Math.Abs(x), 0, largestStep: 1));
        AssertDoesNotConverge(x => Math.Pow(Math.Sin(x), 12) + 1e-30 * Math.Abs(x), 0);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(30)]
    [InlineData(100)]
    public void At_WhenFunctionIsFarSteeperFurtherOut_IsNotTakenForFlat(double largestStep)
    {
        // e^100 is 3e43, and beside that the slope of 1 at 0 looks like nothing
        AssertRelative(1, Derivative.At(Math.Exp, 0, largestStep));
    }

    [Fact]
    public void At_WhenFunctionIsALine_ReturnsItsSlope()
    {
        AssertRelative(3, Derivative.At(x => 3 * x + 0.1, 0.7, largestStep: 1));
    }

    [Fact]
    public void At_WhenAWaveRepeatsWithinTheStep_IsNotFooledByItsZeros()
    {
        // sin(4 * pi * x) is exactly 0 at 0, 1/4, 1/2 and 1, and its slope at 0 is 4 * pi
        AssertRelative(4 * Math.PI, Derivative.At(x => double.SinPi(4 * x), 0, largestStep: 1));
    }

    [Fact]
    public void At_WhenAStepGivesTheSameValueOnBothSides_StillFindsTheSlope()
    {
        // x^3 - x is 0 at -1, 0 and 1, and the fourth step from 0 is 8 / 2^3 = 1. That step alone says that f is flat
        AssertRelative(-1, Derivative.At(x => x * x * x - x, 0, largestStep: 8));
        AssertRelative(-1, Derivative.At(x => 1 + x * x * x - x, 0, largestStep: 8));
        Assert.Equal(0, Derivative.At(x => 1 + x * x * (x * x - 1), 0, largestStep: 8), precision: 6);
    }

    [Fact]
    public void At_WhenTheStepRounds_DividesByTheRealDistance()
    {
        // doubles near 1e9 are 1.2e-7 apart, so 1e9 + 0.1 is really 0.10000002 further
        // f rises by 0.20000005 there, and dividing that by 0.1 would not give 2
        Assert.Equal(2, Derivative.At(x => 2 * (x - 1e9), 1e9, largestStep: 0.1));
    }

    [Fact]
    public void At_WhenBothSidesAreDifferentCurvesWithOneSlope_FindsIt()
    {
        // x * |x| is -x^2 on the left of 0 and x^2 on the right, and both have slope 0 there
        Assert.Equal(0, Derivative.At(x => x * Math.Abs(x), 0, largestStep: 1));
    }

    [Fact]
    public void At_WhenThereIsACorner_GivesTheSlopeOnEachSide()
    {
        // the slope between -step and step would be 0
        var error = Assert.Throws<CalculationException>(() => Derivative.At(Math.Abs, 0, largestStep: 1));
        var beside1 = Assert.Throws<CalculationException>(() => Derivative.At(x => 1 + Math.Abs(x), 0, largestStep: 1));

        Assert.Contains("-1 from the left and 1 from the right", error.Message);
        Assert.Contains("corner", error.Message);
        Assert.Contains("-1 from the left and 1 from the right", beside1.Message);
    }

    [Fact]
    public void At_WhenTheSlopeDoesNotConverge_ThrowsCalculationException()
    {
        AssertDoesNotConverge(x => x < 0 ? 0 : 1, 0); // a jump
        AssertDoesNotConverge(Math.Cbrt, 0); // vertical there
        AssertDoesNotConverge(x => Math.Sin(x) + 1e-6 * Math.Sin(1e7 * x * x), 1); // noise
    }

    [Fact]
    public void At_WhenTheFunctionIsAFloat_SaysThatItIsRounded()
    {
        // a float keeps 7 digits, and subtracting loses more
        var error = Assert.Throws<CalculationException>(
            () => Derivative.At(x => MathF.Sin((float)x), 1, largestStep: 1));

        Assert.Contains("rounded, as a float is", error.Message);
    }

    [Fact]
    public void At_WhenRoundingHidesDigits_IsNotFooledByValuesThatAgree()
    {
        // doubles near 1e9 are 1e-7 apart. The changes in f round to 64, 32 and 16 of those gaps at three steps in a
        // row, which looks like a line of slope 1, but cos(6.3) is 0.99986. Longer steps show that
        Assert.Equal(Math.Cos(6.3), Derivative.At(x => 1e9 + Math.Sin(x), 6.3, largestStep: 1), 1e-5);

        // doubles near 1e10 are 2e-6 apart. The slope is 4 * 3.4^3 = 157.216, but short steps agree on 157.21616
        Assert.Equal(157.216, Derivative.At(x => 1e10 + x * x * x * x, 3.4, largestStep: 1), 1e-4);

        // a change of 1e-13 is small, but still 450 epsilons, so this is not flat. Only 2 digits of it are left
        var error = Assert.Throws<CalculationException>(() => Derivative.At(x => 1 + 1e-13 * x, 0, largestStep: 1));

        Assert.Contains("the rounding of f(0) = 1 could hide a slope as large as 1.2E-13", error.Message);
        Assert.DoesNotContain("corner", error.Message);
    }

    [Theory]
    [InlineData(1e-7)]
    [InlineData(1e-8)]
    [InlineData(1e-9)]
    [InlineData(2e-10)] // 4 digits need a slope of 1.8e-10 or more
    public void At_WhenTheSlopeIsSmallBesideF_IsRightToTheRoundingOfF(double slope)
    {
        // moving f by 1/8 of the largest step rounds by an epsilon or so, and extrapolation makes that 8 times larger
        for (var x = 1.0; x <= 3; x += 0.125)
        {
            var line = Derivative.At(u => 1 + slope * u, x, largestStep: 1);
            var curve = Derivative.At(u => 1000 * (1 + slope * 10 * Math.Exp(u / 30)), 3 * x, largestStep: 3) / 1000;

            Assert.Equal(slope, line, 2e-14);
            Assert.Equal(slope * Math.Exp(x / 10) / 3, curve, 4e-14);
        }
    }

    [Theory]
    [InlineData(1e7)]
    [InlineData(1e8)]
    [InlineData(3e8)]
    public void At_WhenRoundingHidesASlopeNearAMinimum_SaysHowLargeItCouldBe(double height)
    {
        // the slope of x^2 at 1e-7 is 2e-7. That of 1/8 to the side is far larger, but it is not the answer
        foreach (var x in new[] { 0, 1e-7, -1e-7 })
        {
            var error = Assert.Throws<CalculationException>(
                () => Derivative.At(u => height + u * u, x, largestStep: 1));

            Assert.InRange(HiddenSlope(error), 2 * Math.Abs(x), 2e-13 * height);
        }
    }

    [Fact]
    public void At_WhenFewerThanFourDigitsAreClear_Throws()
    {
        // for a step of 1/8 rounding can move the slope by 1.8e-14, which is 1e-4 of 1.8e-10
        Assert.Equal(1.8e-10, Derivative.At(x => 1 + 1.8e-10 * x, 0, largestStep: 1), 1.8e-14);
        AssertDoesNotConverge(x => 1 + 1.7e-10 * x, 0);
    }

    [Fact]
    public void At_WhenAFlatFunctionIsNoisy_ReturnsZero()
    {
        // sin(u)^2 + cos(u)^2 is 1, give or take a gap between doubles, and (u - 1.3)^n is flat at 1.3
        for (var n = 6; n <= 20; n++)
        {
            Assert.Equal(0, Derivative.At(
                u => Math.Pow(Math.Sin(u), 2) + Math.Pow(Math.Cos(u), 2) + Math.Pow(u - 1.3, n), 1.3, largestStep: 1));
        }
    }

    [Theory]
    [InlineData(0.33)]
    [InlineData(0.66)]
    [InlineData(2.47)]
    [InlineData(2.8)]
    public void At_WhenRipplesLineUpAtShortSteps_DoesNotTakeThemForASlope(double x)
    {
        // these are 1e-7 apart, and there the shortest steps happen to agree on a slope of 1e-5 to 2e-4
        AssertDoesNotConverge(u => 1 + 1e-8 * Math.Sin(1e7 * u * u), x);
    }

    [Theory]
    [InlineData(9)]
    [InlineData(10)]
    public void At_WhenTanhIsCloseToOne_AgreesWithItsClosedForm(double x)
    {
        // the derivative is 1 / cosh(x)^2, which is 8e-9 at 10
        Assert.Equal(1, Derivative.At(Math.Tanh, x, largestStep: 1) * Math.Pow(Math.Cosh(x), 2), 1e-4);
    }

    [Theory]
    [InlineData(1e-13)]
    [InlineData(1e-11)]
    [InlineData(1e-9)]
    [InlineData(1e-6)]
    public void At_WhenACornerOrAJumpIsSmallBesideF_StillThrows(double size)
    {
        AssertDoesNotConverge(x => 1 + size * Math.Abs(x), 0);
        AssertDoesNotConverge(x => 1 + size * Math.Max(0, x), 0);
        AssertDoesNotConverge(x => x < 0 ? 1 : 1 + size, 0);
        AssertDoesNotConverge(x => 1 + size * Math.Cbrt(x), 0);
    }

    [Fact]
    public void At_WhenBothSidesDifferByMoreThanRounding_Throws()
    {
        // 9.997e-8 from the left and 1.0003e-7 from the right, where rounding explains a difference of 1e-12 at most
        AssertDoesNotConverge(x => 1 + 1e-7 * x + 3e-11 * Math.Abs(x), 0);
    }

    [Theory]
    [InlineData(1e-5)]
    [InlineData(1e-4)]
    [InlineData(1e-3)]
    public void At_WhenValuesNearXRoundToTheSame_DoesNotTakeThatForFlat(double slope)
    {
        // rounding turns a line into a staircase, and every tread of that is level
        AssertDoesNotConverge(x => 1e9 + slope * Math.Sin(x) - 1e9, 0);
        AssertDoesNotConverge(x => (float)(1 + slope * Math.Sin(x)), 0);
        AssertDoesNotConverge(x => Math.Round(slope * Math.Sin(x), 7), 0);
    }

    [Fact]
    public void At_WhenACornerIsWithinTheStep_NeedsAShorterStepOnlyIfFIsLevelAtX()
    {
        AssertRelative(1, Derivative.At(x => Math.Max(0, x), 0.1, largestStep: 1));

        // max(0, x) is 0 all the way up to 0, but a rounded f looks like that too
        AssertDoesNotConverge(x => Math.Max(0, x), -0.1);
        Assert.Equal(0, Derivative.At(x => Math.Max(0, x), -0.1, largestStep: 0.1));
    }

    [Fact]
    public void At_WhenFunctionHasNoValueThere_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => Derivative.At(x => 1 / (x * x), 0, largestStep: 1));

        Assert.Contains("f(0)", error.Message);
        Assert.DoesNotContain("smaller", error.Message); // no step would help
    }

    [Fact]
    public void At_WhenFunctionStopsThere_NamesThePointOutside()
    {
        // root(x) starts at 0, so it has no slope from the left
        var error = Assert.Throws<CalculationException>(() => Derivative.At(Math.Sqrt, 0, largestStep: 1));

        Assert.Contains("f(-1) is NaN", error.Message);
    }

    [Fact]
    public void At_WhenLargestStepIsTooLongToSucceed_SuggestsASmallerOne()
    {
        // at a millionth, a step of 1 goes past the start of log, and past both sides of the jump in 1 / x
        var log = Assert.Throws<CalculationException>(() => Derivative.At(Math.Log, 1e-6, largestStep: 1));
        var inverse = Assert.Throws<CalculationException>(() => Derivative.At(x => 1 / x, 1e-6, largestStep: 1));

        Assert.Contains("use a smaller largestStep", log.Message);
        Assert.Contains("Use a largestStep well below 1,", inverse.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void At_WhenXIsNotFinite_ThrowsArgumentOutOfRangeException(double x)
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => Derivative.At(_ => 1, x, largestStep: 1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(1e-20)] // 1 + 1e-20 rounds to 1
    public void At_WhenLargestStepIsNotUsable_ThrowsArgumentOutOfRangeException(double largestStep)
    {
        Assert.Throws<ArgumentOutOfRangeException>("largestStep", () => Derivative.At(Math.Sin, 1, largestStep));
    }

    private static void AssertDoesNotConverge(Func<double, double> f, double x)
    {
        var error = Assert.Throws<CalculationException>(() => Derivative.At(f, x, largestStep: 1));

        Assert.Contains("do not converge", error.Message);
    }

    /// <summary>The largest slope that rounding could hide, as the message says it.</summary>
    private static double HiddenSlope(CalculationException error) =>
        double.Parse(error.Message.Split("as large as ")[1].Split(". Take")[0], CultureInfo.InvariantCulture);

    /// <summary>Within a billionth of the exact slope, whatever its size.</summary>
    private static void AssertRelative(double expected, double actual) => Assert.Equal(1, actual / expected, 1e-9);
}
