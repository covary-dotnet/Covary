using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>
/// Both sides of what the solvers of differential equations accept, for steps whose error is a fraction worked out by
/// hand.
/// </summary>
public class DifferentialEquationLimitsTests
{
    [Fact]
    public void SolveAdaptively_WhenTheErrorOfAStepIsKnown_TakesItOnlyWithinTheTolerance()
    {
        // for y' = t^4 the fractions of Dormand and Prince estimate an error of 71/270000 * h^5 in a step of h
        foreach (var (time, height) in UnitPairs)
        {
            double FirstStep(double share) => DifferentialEquation.SolveAdaptively(
                (t, _) => height / time * Math.Pow(t / time, 4), initial: 0, range: (0, 100 * time),
                tolerance: 71 / 270_000.0 * height / share).Times[1] / time;

            Assert.Equal(1, FirstStep(0.99), 1e-12);

            // a shorter one aims for 0.9 of the length that would just do
            Assert.Equal(0.9 * Math.Pow(1.01, -1 / 5.0), FirstStep(1.01), 1e-9);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveStiff_WhenTheErrorOfAStepIsKnown_TakesItOnlyWithinTheTolerance(double time)
    {
        // for y' = t^6, extrapolating Euler's sums from 1 to 6 parts gives an estimate of 7/86400 * h^7, and the check
        // for a jump adds h^7 / 720. That is 127/86400 in all
        // the steps grow 5 times each until that is too much, so look at the last of those
        var grown = ShortestStep(100 * time);
        while (5 * grown <= time) grown *= 5;

        bool IsTaken(double share)
        {
            var path = DifferentialEquation.SolveStiff(
                (t, _) => Math.Pow(t / time, 6) / time, initial: 0, range: (0, 100 * time),
                tolerance: 127 / 86400.0 * Math.Pow(grown / time, 7) / share, until: (t, _) => t > 3 * time);
            return StepsOf(path).Any(step => Math.Abs(step / grown - 1) < 1e-6);
        }

        Assert.True(IsTaken(0.7));
        Assert.False(IsTaken(1.4));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Solvers_WhenTheyStartWithTheShortestStep_GrowItFiveTimesAndLeaveNoTinyOneAtTheEnd(bool isStiff)
    {
        // nothing happens here, so only the rules for the length of a step decide. The longest is 1/100 of the range
        var lastSteps = new List<double>();
        for (var to = 1.0; to < 2; to += 0.02)
        {
            var steps = StepsOf(Solve(isStiff, (0, to)));
            lastSteps.Add(steps[^1] / (to / 100));

            Assert.Equal(ShortestStep(to), steps[0]);
            for (var i = 1; i < 15; i++) Assert.Equal(5, steps[i] / steps[i - 1], 1e-9);
            Assert.Equal(to / 100, steps[^2], 1e-14);
        }

        // what is left at the end is a step of its own from 0.1 of the usual length on, and joins the last one below
        Assert.InRange(lastSteps.Min(), 0.1, 0.15);
        Assert.InRange(lastSteps.Max(), 1.05, 1.1);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(-1e6)]
    public void Solvers_WhenTheRangeIsAFewHundredDoubles_TakeStepsOfSixteen(double from)
    {
        // a shorter step would measure the slope twice at the same double
        var to = from + Math.Sign(from) * 160 * (Math.BitIncrement(Math.Abs(from)) - Math.Abs(from));

        Assert.Equal(11, Solve(isStiff: false, (from, to)).Times.Length);
        Assert.Equal(11, Solve(isStiff: true, (from, to)).Times.Length);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveAdaptively_WhenSlopeDropsAtTheStart_RefusesStepsUnderSixteenGaps(double from)
    {
        // slope is high at the start and 0 right after it. One step then gives 35/384 * h * high and two halves give
        // half of that, so they differ by the tolerance at one length h only
        Trajectory<double> Follow(double gaps)
        {
            var length = gaps * (Math.BitIncrement(from) - from);
            var high = 1e-8 / (35 / 768.0 * length);
            return DifferentialEquation.SolveAdaptively(
                (t, _) => t == from ? high : 0, initial: 0, range: (from, 2 * from), tolerance: 1e-8);
        }

        Assert.Equal(0, Follow(24).Values[^1], 3e-8);
        var error = Assert.Throws<CalculationException>(() => Follow(12));
        Assert.StartsWith("The steps became too short", error.Message);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void At_WhenSlopeHasChanged_AllowsABillionthOfY(double rate)
    {
        var factor = 1.0;
        var path = DifferentialEquation.Solve((_, _) => factor * rate, initial: 0, range: (0, 1), steps: 1);

        factor = 1 + 0.5e-9;
        Assert.Equal(0.5 * rate, path.At(0.5), 1e-9 * rate);

        factor = 1 + 2e-9;
        Assert.Throws<InvalidOperationException>(() => path.At(0.5));
    }

    [Fact]
    public void SolveBoundaryValues_WhenTheMissOfACubicIsKnown_HalvesTheIntervalsOnlyAboveTheTolerance()
    {
        // the parabola through t^3 at both ends and in the middle of an interval h misses it by at most
        // root(1/12) / 6 * h^3, and that times h is compared with the tolerance
        foreach (var height in Units)
        {
            int Intervals(double share)
            {
                var allowed = height * Math.Sqrt(1 / 12.0) / 6 * 1e-8 / share;
                var path = DifferentialEquation.SolveBoundaryValues(
                    (t, _) => [height * t * t * t],
                    (start, _) => [start[0]],
                    guess: _ => [0],
                    range: (0, 1),
                    tolerance: allowed / Math.Max(1, height / 4)); // y ends at height / 4

                return path.Times.Length - 1;
            }

            // it starts with 100, and the last check halves them all once more
            Assert.Equal(200, Intervals(0.8));
            Assert.Equal(400, Intervals(1.25));
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveBoundaryValues_WhenAConditionMagnifiesTheError_HalvesUntilYMovesByTheTolerance(double height)
    {
        // y' = t^4 ends at 1/5, and Simpson's rule, which a cubic comes to, is off by h^4 / 120 there. The other value
        // is a constant c with y(1) = 1/5 + c / 100, so it should be 0 and is off by 100 times as much
        // from h = 0.01 to 0.005, that error falls by 15/16 of itself. All of it is in units of height
        int Intervals(double share) => DifferentialEquation.SolveBoundaryValues(
            (t, _) => [height * Math.Pow(t, 4), 0],
            (start, end) => [start[0], end[0] - 0.2 * height - end[1] / 100],
            guess: _ => [0, 0],
            range: (0, 1),
            tolerance: 15 / 16.0 * 1e-8 / 120 * 100 * height / share).Times.Length - 1;

        Assert.Equal(200, Intervals(0.8));
        Assert.Equal(400, Intervals(1.25));
    }

    [Fact]
    public void SolveBoundaryValues_WhenEveryStepOnlyHalvesTheError_StopsAfterAHundred()
    {
        // y never changes, and y^2 = 0 only touches the axis, so Newton's method goes from y to y / 2. A tolerance of
        // 1e-14 needs about 53 halvings, and one of 1e-34 about 120
        double Solve(double tolerance) => DifferentialEquation.SolveBoundaryValues(
            (_, _) => [0],
            (start, _) => [start[0] * start[0]],
            guess: _ => [1],
            range: (0, 1),
            tolerance).Values[0][0];

        Assert.Equal(0, Solve(1e-14), 1e-14);
        Assert.Contains("did not settle", Assert.Throws<CalculationException>(() => Solve(1e-34)).Message);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveBoundaryValues_WhenTheFirstStepIsFarTooLong_ShortensItToATenMillionth(double time)
    {
        // y never changes, and has to make weak * y - 1 + 4 * max(0, y - 0.5) equal to 0, so it is about 0.75. From 0
        // only weak shows, so the first step goes to 1 / weak. It gets closer only if it ends below about 1, so a
        // share under weak is needed. Halving 1 comes to 1.2e-7, which is allowed, and then to 6e-8
        double Solve(double weak) => DifferentialEquation.SolveBoundaryValues(
            (_, _) => [0],
            (start, _) => [weak * start[0] - 1 + 4 * Math.Max(0, start[0] - 0.5)],
            _ => [0],
            (0, time),
            1e-8).Values[0][0];

        Assert.Equal(0.75, Solve(2e-7), 1e-6);
        Assert.Contains("get stuck", Assert.Throws<CalculationException>(() => Solve(8e-8)).Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(-1e6)]
    public void SolveStiff_WhenSlopeEndsJustAboveY_NeedsAHundredMillionthOfRoom(double y)
    {
        // to see how slope changes with y, it is asked at y + 1e-8 * |y|, or at 1e-8 if y is 0
        Trajectory<double> Solve(double share)
        {
            var end = y + share * 1e-8 * (y == 0 ? 1 : Math.Abs(y));
            return DifferentialEquation.SolveStiff((_, x) => x > end ? double.NaN : 0, y, (0, 1), 1e-8);
        }

        Assert.Equal(y, Solve(1.5).Values[^1]);
        Assert.Contains("if y[0] changes a little", Assert.Throws<CalculationException>(() => Solve(0.5)).Message);
    }

    [Fact]
    public void SolveBoundaryValues_WhenRoundingHidesTheTenthDigit_SaysThatItIsRounding()
    {
        // y should be 1/3, and never changes. Beside 2^19, doubles are q = 2^-33 apart, and 2^33 is one less than a
        // multiple of 3. So what is left is at least q / 3 = 4e-11, and no step makes that smaller
        const double large = 524_288, third = 1 / 3.0;

        double Solve(double tolerance) => DifferentialEquation.SolveBoundaryValues(
            (_, _) => [0], (start, _) => [large + start[0] - large - third], _ => [0], (0, 1), tolerance).Values[0][0];

        Assert.Equal(third, Solve(1e-8), 1e-8);
        Assert.StartsWith("Rounding moves y", Assert.Throws<CalculationException>(() => Solve(1e-12)).Message);
    }

    [Theory]
    [InlineData(-20)]
    [InlineData(0)]
    [InlineData(20)]
    public void SolveBoundaryValues_WhenSlopeJumpsAtOnePoint_StopsWhereHalvesAreUnderSixteenGaps(int power)
    {
        // slope is high in the middle of the range, and 0 beside it. A parabola from there falls to root(1/12) * (1/2
        // + root(1/12)) * 2 = 0.455 of that at the first place where the miss is measured
        // halved 41 times, 1/100 of the range is 41 gaps between doubles there, and once more is 20
        var length = Math.Pow(2, power);
        Trajectory<Vector<double>> Solve(int halvings)
        {
            var shortest = 0.01 * length / Math.Pow(2, halvings);
            var high = 1e-8 / (0.455 * 1.3 * shortest);
            return DifferentialEquation.SolveBoundaryValues(
                (t, _) => [t == length / 2 ? high : 0], (start, _) => [start[0]], _ => [0], (0, length), 1e-8);
        }

        Assert.Equal(0, Solve(41).Values[^1][0], 1e-8);
        Assert.Contains("too short", Assert.Throws<CalculationException>(() => Solve(42)).Message);
    }

    /// <summary>16 gaps between doubles at the end of a range that begins at 0.</summary>
    private static double ShortestStep(double to) => 16 * (Math.BitIncrement(to) - to);

    private static double[] StepsOf(Trajectory<double> path) =>
        [.. path.Times.Zip(path.Times.Skip(1), (time, next) => next - time)];

    /// <summary>A line that rises by 1. SolveAdaptively starts short only if until is true at the start.</summary>
    private static Trajectory<double> Solve(bool isStiff, (double From, double To) range)
    {
        bool IsAtAnEnd(double t, double y) => t == range.From || t == range.To;

        return isStiff
            ? DifferentialEquation.SolveStiff((_, _) => 1, initial: 0, range, tolerance: 1e-8)
            : DifferentialEquation.SolveAdaptively((_, _) => 1, initial: 0, range, tolerance: 1e-8, IsAtAnEnd);
    }
}
