using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class DifferentialEquationTests
{
    [Fact]
    public void SolveAdaptively_WhenVectorsAreInBrackets_FindsWhenABallLands()
    {
        // up at 10 m/s from the ground, so its height is 10 * t - 9.81 / 2 * t^2, which is 0 at t = 20 / 9.81
        var ball = DifferentialEquation.SolveAdaptively(
            (t, y) => [y[1], -9.81], [0, 10], range: (0, 60), tolerance: 1e-8, until: (t, y) => y[0] < 0);

        Assert.Equal(20 / 9.81, ball.Times[^1], 1e-9);
    }

    [Fact]
    public void Solve_WhenOneStepIsTaken_MatchesHandWorkedValue()
    {
        // y' = y from 1. The four slopes are 1, 1 + 1/2 = 1.5, 1 + 1.5/2 = 1.75 and 1 + 1.75 = 2.75
        // so y = 1 + (1 + 2 * 1.5 + 2 * 1.75 + 2.75) / 6 = 65/24
        var path = DifferentialEquation.Solve((_, y) => y, initial: 1, range: (0, 1), steps: 1);

        Assert.Equal([0, 1], path.Times);
        Assert.Equal(1, path.Values[0]);
        Assert.Equal(65.0 / 24, path.Values[1], 1e-15);
    }

    [Fact]
    public void Solve_WhenSlopeDependsOnlyOnTime_IsExactForACubic()
    {
        // t^4 has slope 4 * t^3, and Simpson's rule is exact for a cubic
        var path = DifferentialEquation.Solve((t, _) => 4 * t * t * t, initial: 0, range: (0, 2), steps: 1);

        Assert.Equal(16, path.Values[^1], 1e-14);
    }

    [Fact]
    public void Solve_WhenObjectCools_FollowsTheExponentialAtEveryTime()
    {
        // 80 degrees above the room, and cooling by half of the difference per minute: y = 80 * exp(-t / 2)
        var path = DifferentialEquation.Solve((_, y) => -0.5 * y, initial: 80, range: (0, 10), steps: 200);

        Assert.Equal(201, path.Times.Length);
        Assert.All(
            path.Times.Zip(path.Values),
            point => Assert.Equal(80 * Math.Exp(-point.First / 2), point.Second, 1e-6));
    }

    [Fact]
    public void Solve_WhenGrowthIsLogistic_MatchesTheClosedForm()
    {
        // y' = y * (1 - y) from 0.01 has the solution 1 / (1 + 99 * exp(-t))
        var path = DifferentialEquation.Solve((_, y) => y * (1 - y), initial: 0.01, range: (0, 5), steps: 100);

        Assert.Equal(1 / (1 + 99 * Math.Exp(-5)), path.Values[^1], 1e-7);
    }

    [Fact]
    public void Solve_WhenMassIsOnASpring_ReturnsAfterOnePeriod()
    {
        // position' = velocity and velocity' = -position, so the position is cos(t) and the velocity -sin(t)
        var path = DifferentialEquation.Solve(
            (_, y) => Vector<double>.From([y[1], -y[0]]),
            initial: Vector<double>.From([1, 0]),
            range: (0, 2 * Math.PI),
            steps: 1000);

        Assert.Equal(-1, path.Values[500][0], 1e-10);
        Assert.Equal(1, path.Values[^1][0], 1e-10);
        Assert.Equal(0, path.Values[^1][1], 1e-10);
    }

    [Fact]
    public void Solve_WhenStepIsHalved_MakesTheErrorSixteenTimesSmaller()
    {
        double Error(int steps) =>
            Math.E - DifferentialEquation.Solve((_, y) => y, initial: 1, range: (0, 1), steps).Values[^1];

        Assert.Equal(16, Error(50) / Error(100), 0.5);
    }

    [Fact]
    public void Solve_WhenGoingBackwards_ReturnsToTheStart()
    {
        // y' = t * y has the solution exp(t^2 / 2)
        var path = DifferentialEquation.Solve(
            (t, y) => t * y, initial: Math.Exp(2), range: (2, 0), steps: 200);

        Assert.Equal(0, path.Times[^1]);
        Assert.Equal(1, path.Values[^1], 1e-8);
    }

    [Fact]
    public void Solve_WhenVectorHasOneValue_MatchesTheSingleValue()
    {
        var single = DifferentialEquation.Solve((t, y) => t - y, initial: 3, range: (0, 2), steps: 10);
        var vector = DifferentialEquation.Solve(
            (t, y) => Vector<double>.From([t - y[0]]), Vector<double>.From([3]), range: (0, 2), steps: 10);

        Assert.Equal(single.Times, vector.Times);
        Assert.Equal(single.Values, vector.Values.Select(y => y[0]));
    }

    [Fact]
    public void Solve_WhenStartIsChangedLater_KeepsThePath()
    {
        var initial = Vector<double>.From([1]);
        var path = DifferentialEquation.Solve((_, y) => y, initial, range: (0, 1), steps: 1);

        initial[0] = 5;

        Assert.Equal(1, path.Values[0][0]);
    }

    [Fact]
    public void Solve_WhenSlopeReusesOneVector_GivesTheSameValues()
    {
        // y' = y, so with one step the hand-worked value is 65/24 again
        var shared = new Vector<double>(1);

        var path = DifferentialEquation.Solve((_, y) =>
        {
            shared[0] = y[0];
            return shared;
        }, Vector<double>.From([1]), range: (0, 1), steps: 1);

        Assert.Equal(65.0 / 24, path.Values[1][0], 1e-15);
    }

    [Fact]
    public void Solve_WhenSlopeChangesTheVectorItIsGiven_GivesTheSameValues()
    {
        // y' = 2 * y, worked out in place. From 1 the slopes are 2, 4, 6 and 14, so y = 1 + (2 + 8 + 12 + 14) / 6 = 7
        var path = DifferentialEquation.Solve((_, y) =>
        {
            y[0] *= 2;
            return y;
        }, Vector<double>.From([1]), range: (0, 1), steps: 1);

        Assert.Equal(1, path.Values[0][0]);
        Assert.Equal(7, path.Values[1][0], 1e-14);
    }

    [Fact]
    public void Solve_WhenSolutionBlowsUp_NamesTheTime()
    {
        // y' = y^2 from 1 has the solution 1 / (1 - t), which has no value at 1
        var error = Assert.Throws<CalculationException>(
            () => DifferentialEquation.Solve((_, y) => y * y, initial: 1, range: (0, 2), steps: 2000));

        Assert.Contains("t = 1.00", error.Message);
    }

    [Fact]
    public void Solve_WhenSlopeHasNoValue_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(
            () => DifferentialEquation.Solve((t, _) => 1 / t, initial: 0, range: (0, 1), steps: 10));

        Assert.Contains("t = 0.1", error.Message);
    }

    [Fact]
    public void Solve_WhenAnArgumentIsNotUsable_NamesIt()
    {
        void Solve(double initial = 1, double from = 0, double to = 1, int steps = 1) =>
            DifferentialEquation.Solve((_, y) => y, initial, (from, to), steps);

        Assert.Throws<ArgumentOutOfRangeException>("initial", () => Solve(initial: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("range", () => Solve(from: double.NegativeInfinity));
        var noEnd = Assert.Throws<ArgumentOutOfRangeException>("range", () => Solve(to: double.NaN));
        Assert.Contains("(0, NaN)", noEnd.Message);
        Assert.Throws<ArgumentOutOfRangeException>("steps", () => Solve(steps: 0));

        var error = Assert.Throws<ArgumentException>("initial", () => DifferentialEquation.Solve(
            (_, y) => y, Vector<double>.From([1, double.NaN]), range: (0, 1), steps: 1));
        Assert.Contains("initial[1]", error.Message);

        Assert.Throws<ArgumentException>("initial", () => DifferentialEquation.Solve(
            (_, y) => y, new Vector<double>(0), range: (0, 1), steps: 1));
    }

    [Fact]
    public void SolveAdaptively_WhenOneStepIsLongEnough_MatchesHandWorkedValue()
    {
        // for y' = y, a step of 1 adds up the series of e as far as 1/120, and this method leaves 1/600 after it
        // 1 + 1 + 1/2 + 1/6 + 1/24 + 1/120 + 1/600 = 1631/600. The longest step is 1/100 of the range, so go to 100
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => y, initial: 1, range: (0, 100), tolerance: 0.01);

        Assert.Equal(1, path.Times[1]);
        Assert.Equal(1631.0 / 600, path.Values[1], 1e-14);
    }

    [Fact]
    public void SolveAdaptively_WhenSlopeDependsOnTimeAndValue_MatchesTheClosedForm()
    {
        // y' = t * y from 1 has the solution exp(t^2 / 2). This tolerance allows the longest step, 0.03, all the way
        // the error is then about 2e-9 of y, and 3e-8 if the second slope is measured at the start of the step
        var path = DifferentialEquation.SolveAdaptively((t, y) => t * y, initial: 1, range: (0, 3), tolerance: 1);

        Assert.Equal(101, path.Times.Length);
        Assert.Equal(1, path.Values[^1] / Math.Exp(4.5), 5e-9);
    }

    [Fact]
    public void SolveAdaptively_WhenToleranceIsThirtyTwoTimesSmaller_HalvesTheStep()
    {
        // for y' = 5 * t^4 the answer of order 5 is exact, and the one of order 4 is off by 71/54000 * step^5. That is
        // 5 * (-71/16695 * (3/10)^4 + 71/1920 * (4/5)^4 - 17253/339200 * (8/9)^4 + 22/525 - 1/40), without its sign
        // the first step tried is 1, which is too long for both tolerances. The next is 0.9 of the longest allowed
        double FirstStep(double tolerance) => DifferentialEquation.SolveAdaptively(
            (t, _) => 5 * Math.Pow(t, 4), initial: 0, range: (0, 100), tolerance).Times[1];

        Assert.Equal(0.9 * Math.Pow(1e-4 * 54000 / 71, 1.0 / 5), FirstStep(1e-4), 1e-10);
        Assert.Equal(2, FirstStep(1e-4) / FirstStep(1e-4 / 32), 1e-10);
    }

    [Fact]
    public void SolveAdaptively_WhenObjectCools_FollowsTheExponentialAtEveryTime()
    {
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => -0.5 * y, initial: 80, range: (0, 10), tolerance: 1e-10);

        Assert.Equal((0, 10), (path.Times[0], path.Times[^1]));
        Assert.All(
            path.Times.Zip(path.Values),
            point => Assert.Equal(80 * Math.Exp(-point.First / 2), point.Second, 1e-8));
    }

    [Fact]
    public void SolveAdaptively_WhenMassIsOnASpring_ReturnsAfterTenPeriods()
    {
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => Vector<double>.From([y[1], -y[0]]),
            initial: Vector<double>.From([1, 0]),
            range: (0, 20 * Math.PI),
            tolerance: 1e-10);

        // about 1600 steps, each with an error of up to 1e-10
        Assert.Equal(1, path.Values[^1][0], 2e-7);
        Assert.Equal(0, path.Values[^1][1], 2e-7);
    }

    [Fact]
    public void SolveAdaptively_WhenCometPassesItsStar_TakesShortStepsOnlyThere()
    {
        // with gravity of 1 / r^2, an orbit with a long half-axis of 1 takes 2 * pi. This one starts 1.9 from the star
        // and passes it at a distance of 0.1, halfway through
        static Vector<double> Slope(double t, Vector<double> y)
        {
            var distance = Math.Sqrt(y[0] * y[0] + y[1] * y[1]);
            var pull = -1 / (distance * distance * distance);
            return Vector<double>.From([y[2], y[3], pull * y[0], pull * y[1]]);
        }

        var initial = Vector<double>.From([1.9, 0, 0, Math.Sqrt(0.1 / 1.9)]);
        var path = DifferentialEquation.SolveAdaptively(
            Slope, initial, range: (0, 2 * Math.PI), tolerance: 1e-8);

        var steps = path.Times.Skip(1).Zip(path.Times, (next, t) => next - t).ToArray();
        var shortest = steps.Min();
        Assert.Equal(Math.PI, path.Times[Array.IndexOf(steps, shortest)], 0.01);
        Assert.True(steps.Max() > 20 * shortest);
        Assert.InRange(steps.Length, 150, 200);

        // it is back at the start, and the same number of even steps loses the orbit completely
        var even = DifferentialEquation.Solve(Slope, initial, range: (0, 2 * Math.PI), steps.Length);
        Assert.Equal(1.9, path.Values[^1][0], 1e-6);
        Assert.True(Math.Abs(even.Values[^1][0] - 1.9) > 0.1);
    }

    [Fact]
    public void SolveAdaptively_WhenToleranceIsSmaller_MakesTheErrorSmallerByAsMuch()
    {
        double Error(double tolerance) => Math.Abs(Math.Sin(50) - DifferentialEquation.SolveAdaptively(
            (_, y) => [y[1], -y[0]], [0, 1], (0, 50), tolerance).Values[^1][0]);

        Assert.InRange(Error(1e-7) / Error(1e-10), 500, 2000);
    }

    [Fact]
    public void SolveAdaptively_WhenValuesAreLarge_TreatsToleranceAsAShare()
    {
        var one = DifferentialEquation.SolveAdaptively((_, y) => y, initial: 1, range: (0, 20), tolerance: 1e-8);
        var billion = DifferentialEquation.SolveAdaptively((_, y) => y, initial: 1e9, range: (0, 20), tolerance: 1e-8);

        Assert.Equal(one.Times.Length, billion.Times.Length);
        Assert.Equal(1, billion.Values[^1] / (1e9 * one.Values[^1]), 1e-12);
    }

    [Fact]
    public void SolveAdaptively_WhenOnlyTheFirstValueChanges_StillMeetsItsTolerance()
    {
        // the first value follows sin(20 * t), and the second stays at 1, so it never has an error
        var path = DifferentialEquation.SolveAdaptively(
            (t, _) => Vector<double>.From([20 * Math.Cos(20 * t), 0]),
            initial: Vector<double>.From([0, 1]),
            range: (0, 10),
            tolerance: 1e-10);

        Assert.Equal(Math.Sin(200), path.Values[^1][0], 1e-8);
    }

    [Fact]
    public void SolveAdaptively_WhenGoingBackwards_ReturnsToTheStart()
    {
        // y' = t * y has the solution exp(t^2 / 2)
        var path = DifferentialEquation.SolveAdaptively(
            (t, y) => t * y, initial: Math.Exp(2), range: (2, 0), tolerance: 1e-10);

        Assert.Equal(0, path.Times[^1]);
        Assert.Equal(1, path.Values[^1], 1e-9);
        Assert.Equal(path.Times.OrderDescending(), path.Times);
    }

    [Fact]
    public void SolveAdaptively_WhenHeaterSwitchesOn_FindsTheJump()
    {
        // 5 degrees above the room, and cooling. From 0.7 on, a heater pulls it towards 10 instead of 0
        var path = DifferentialEquation.SolveAdaptively(
            (t, y) => (t < 0.7 ? 0 : 10) - y, initial: 5, range: (0, 3), tolerance: 1e-10);

        // the step over the jump can be off by about 170 times the tolerance
        var expected = 5 * Math.Exp(-3) + 10 * (1 - Math.Exp(-(3 - 0.7)));
        Assert.Equal(expected, path.Values[^1], 2e-8);
    }

    [Fact]
    public void SolveAdaptively_WhenSlopeJumps_IsOnlyExactIfItStartsAgainThere()
    {
        // a heater pulls y towards 1 from t = c on, so y = 1 - exp(-k * (t - c)) after that
        const double k = 57.99409253916901, c = 1.6882834675201603, tolerance = 1e-5;
        double Exact(double t) => 1 - Math.Exp(-k * (t - c));

        // in the step over this c the terms of the estimated error almost cancel, and the real one is 0.018
        var over = DifferentialEquation.SolveAdaptively((t, y) => -k * (y - (t > c ? 1 : 0)), 0, (0, 2), tolerance);
        var after = Array.FindIndex(over.Times, t => t > c);
        Assert.InRange(Math.Abs(over.Values[after] - Exact(over.Times[after])), 1000 * tolerance, 0.02);

        var before = DifferentialEquation.SolveAdaptively((_, y) => -k * y, 0, (0, c), tolerance);
        var path = DifferentialEquation.SolveAdaptively((_, y) => -k * (y - 1), before.Values[^1], (c, 2), tolerance);
        for (var i = 0; i < path.Times.Length; i++)
        {
            Assert.Equal(Exact(path.Times[i]), path.Values[i], 3 * tolerance);
        }
    }

    [Fact]
    public void SolveAdaptively_WhenNothingHappensForALongTime_StillSeesAShortChange()
    {
        // on from 50.3 to 51.5, which is just over 1/100 of the range
        var path = DifferentialEquation.SolveAdaptively(
            (t, _) => t is > 50.3 and < 51.5 ? 1 : 0, initial: 0, range: (0, 100), tolerance: 1e-8);

        // two jumps, each off by up to about 170 times the tolerance
        Assert.Equal(1.2, path.Values[^1], 4e-6);
    }

    [Fact]
    public void SolveAdaptively_WhenALongStepLeavesTheDomain_TriesAShorterOne()
    {
        // y' = -200 * y^(3/2) from 1 has the solution 1 / (1 + 100 * t)^2. The first step is 0.1, and following the
        // first slope for even a fifth of it gives 1 - 200 / 50 = -3, which has no root
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => -200 * y * Math.Sqrt(y), initial: 1, range: (0, 10), tolerance: 1e-10);

        Assert.Equal(1 / (1001.0 * 1001), path.Values[^1], 1e-9);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(10)]
    [InlineData(90)]
    [InlineData(300)]
    public void SolveAdaptively_WhenATankFillsFromEmpty_MeetsTheToleranceNearTheStart(double rate)
    {
        // a tank that leaks as the root of its height. With y = s^2 the equation is 2 * s * s' = rate * (1 - s), so it
        // reaches s^2 at the time -2 * (s + log(1 - s)) / rate
        const double tolerance = 1e-6;
        double TimeTo(double s) => -2 * (s + Math.Log(1 - s)) / rate;
        double Slope(double t, double y) => rate * (1 - Math.Sqrt(y));

        var path = DifferentialEquation.SolveAdaptively(Slope, initial: 0, range: (0, 1), tolerance);

        for (var s = 0.01; s < 0.75; s += 0.01)
        {
            Assert.Equal(s * s, path.At(TimeTo(s)), 3 * tolerance);
        }

        // near s = 0.01 it is still in its first step, or just after it
        foreach (var s in new[] { 0.01, 0.5 })
        {
            var filled = DifferentialEquation.SolveAdaptively(Slope, 0, (0, 1), tolerance, until: (_, y) => y > s * s);
            Assert.Equal(TimeTo(s), filled.Times[^1], 3 * tolerance / Slope(0, s * s));
        }
    }

    [Fact]
    public void SolveAdaptively_WhenATankIsMeasuredInMillionths_StillChecksItsFirstStep()
    {
        // the tank above in units of 1e-6, so a tolerance of 1e-17 asks for 11 digits. Rounding moves y by about 1e-22
        const double unit = 1e-6, tolerance = 1e-17;
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => unit * (1 - Math.Sqrt(y / unit)), initial: 0, range: (0, 2), tolerance);

        for (var s = 0.01; s < 0.75; s += 0.01)
        {
            Assert.Equal(unit * s * s, path.At(-2 * (s + Math.Log(1 - s))), 4 * tolerance);
        }
    }

    [Theory]
    [InlineData(0.1, 1)]
    [InlineData(1.0 / 3, 1)]
    [InlineData(0.5, 1)]
    [InlineData(0.5, -1)]
    [InlineData(0.75, 50)]
    public void SolveAdaptively_WhenOneOfTwoValuesStartsSteep_MeetsTheToleranceInBoth(double power, double end)
    {
        // t^power is infinitely steep at 0, and its integral is t^(power + 1) / (power + 1). The other value is sin(t)
        const double tolerance = 1e-7;
        var path = DifferentialEquation.SolveAdaptively(
            (t, _) => [Math.Cos(t), Math.Pow(Math.Abs(t), power)], [0, 0], (0, end), tolerance);

        for (var i = 1; i < 10; i++)
        {
            var (t, y) = (path.Times[i], path.Values[i]);
            var area = Math.Sign(t) * Math.Pow(Math.Abs(t), power + 1) / (power + 1);
            Assert.Equal(Math.Sin(t), y[0], 3 * tolerance);
            Assert.Equal(area, y[1], 3 * tolerance);
        }
    }

    [Theory]
    [InlineData(0, 1e-6, 0)]
    [InlineData(0, 1, 0)]
    [InlineData(0, 1e6, 0)]
    [InlineData(0, 1, 1e6)]
    [InlineData(5, 1, 0)]
    [InlineData(5, -1, 0)]
    public void SolveAdaptively_WhenTwoHalvesDifferFromTheFirstStep_ShortensItOnlyAboveTheTolerance(
        double from, double length, double initial)
    {
        // for y' = root(time since the start) the fractions of the method give 0.65537 * h^1.5 in one step and
        // 0.66267 * h^1.5 in two halves of it. The estimated error is far smaller, so without the halves every step
        // would be the longest
        var longest = Math.Abs(length) / 100;
        var difference = 0.0073 * Math.Pow(longest, 1.5) / Math.Max(1, initial);
        double TimeTaken(int steps, double tolerance)
        {
            var path = DifferentialEquation.SolveAdaptively(
                (t, _) => Math.Sqrt(Math.Abs(t - from)), initial, (from, from + length), tolerance);
            return Math.Abs(path.Times[steps] - from);
        }

        Assert.Equal(2 * longest, TimeTaken(2, 1.1 * difference), 1e-12 * Math.Abs(length));
        Assert.InRange(TimeTaken(1, 0.9 * difference), 0.5 * longest, 0.95 * longest);
    }

    [Fact]
    public void SolveAdaptively_WhenThePathIsSmooth_ChecksOnlyTheFirstStepTwice()
    {
        // the longest steps are good enough, so there are 100. Each takes 6 slopes, after 1 at the start, and the two
        // halves of the first take 7 each
        var slopes = 0;
        var path = DifferentialEquation.SolveAdaptively((_, y) =>
        {
            slopes++;
            return -y;
        }, initial: 1, range: (0, 1), tolerance: 1e-8);

        Assert.Equal(101, path.Times.Length);
        Assert.Equal(1 + 100 * 6 + 2 * 7, slopes);
        Assert.Equal(Math.Exp(-1), path.Values[^1], 1e-10);
    }

    [Theory]
    [InlineData(1e-13)]
    [InlineData(1e-17)]
    public void SolveAdaptively_WhenToleranceIsCloseToRounding_StillTakesTheFirstStep(double tolerance)
    {
        // a step and two halves of it differ in the last digit of some of the 100 values. At a time of a million the
        // shortest step still moves y by more than that, so a shorter one does not help
        var rates = Enumerable.Range(1, 100).Select(i => i / 100.0).ToArray();

        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => Vector<double>.Create(100, i => -rates[i] * y[i]),
            Enumerable.Repeat(1.0, 100).ToArray(),
            range: (1e6, 1e6 + 1),
            tolerance);

        for (var i = 0; i < 100; i++)
        {
            Assert.Equal(Math.Exp(-rates[i]), path.Values[^1][i], 1e-13);
        }
    }

    [Theory]
    [InlineData(0.1 + 0.2, 0.3)]
    [InlineData(1, 1 + 3e-13)]
    [InlineData(1 + 3e-13, 1)]
    public void SolveAdaptively_WhenRangeIsAlmostEmpty_ReachesTheEnd(double from, double to)
    {
        // the first range is one gap between doubles, because 0.1 + 0.2 is rounded up. The others are 1351 gaps, and
        // 1/100 of that is too short to measure the slope at six different times
        var path = DifferentialEquation.SolveAdaptively((_, y) => y, initial: 1, (from, to), tolerance: 1e-8);

        Assert.Equal(to, path.Times[^1]);
        Assert.Equal(1 + (to - from), path.Values[^1], 1e-15);
    }

    [Fact]
    public void SolveAdaptively_WhenRangeIsEmpty_ReturnsOnlyTheStart()
    {
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => y, initial: 3, range: (1, 1), tolerance: 1e-6);

        Assert.Equal([1], path.Times);
        Assert.Equal([3], path.Values);
    }

    [Fact]
    public void SolveAdaptively_WhenStartIsChangedLater_KeepsThePath()
    {
        var initial = Vector<double>.From([1]);
        var path = DifferentialEquation.SolveAdaptively((_, y) => y, initial, range: (0, 1), tolerance: 1e-6);

        initial[0] = 5;

        Assert.Equal(1, path.Values[0][0]);
    }

    [Fact]
    public void SolveAdaptively_WhenSlopeReusesOneVector_GivesTheSameValues()
    {
        // y' = y with a first step of 1, so the hand-worked value is 1631/600 again
        var shared = new Vector<double>(1);

        var path = DifferentialEquation.SolveAdaptively((_, y) =>
        {
            shared[0] = y[0];
            return shared;
        }, Vector<double>.From([1]), range: (0, 100), tolerance: 0.01);

        Assert.Equal(1631.0 / 600, path.Values[1][0], 1e-14);
        Assert.Equal(1631.0 / 600 * 1631 / 600, path.Values[2][0], 1e-13);
    }

    [Fact]
    public void SolveAdaptively_WhenSlopeChangesTheVectorItIsGiven_GivesTheSameValues()
    {
        // y' = 2 * y, worked out in place. With a first step of 1/2, 2 * y * 1/2 = y, so the value is 1631/600 again
        var path = DifferentialEquation.SolveAdaptively((_, y) =>
        {
            y[0] *= 2;
            return y;
        }, Vector<double>.From([1]), range: (0, 50), tolerance: 0.01);

        Assert.Equal(1, path.Values[0][0]);
        Assert.Equal(1631.0 / 600, path.Values[1][0], 1e-14);
    }

    [Fact]
    public void SolveAdaptively_WhenSolutionBlowsUp_NamesTheTime()
    {
        // y' = y^2 from 1 has the solution 1 / (1 - t), which has no value at 1
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveAdaptively(
            (_, y) => y * y, initial: 1, range: (0, 2), tolerance: 1e-8));

        Assert.Contains("too short at t = 1.00000000", error.Message);
    }

    [Fact]
    public void SolveAdaptively_WhenSlopeHasNoValue_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveAdaptively(
            (t, _) => 1 / t, initial: 0, range: (0, 1), tolerance: 1e-8));

        Assert.Contains("too short at t = 0.", error.Message);
    }

    [Fact]
    public void Slope_WhenItGivesAnotherNumberOfValues_ThrowsAndSaysHowMany()
    {
        var initial = Vector<double>.From([1, 2]);

        Assert.All(
            new Action[]
            {
                () => DifferentialEquation.Solve((_, y) => y[..1], initial, (0, 1), steps: 10),
                () => DifferentialEquation.SolveAdaptively((_, y) => y[..1], initial, (0, 1), 1e-8),
                () => DifferentialEquation.SolveStiff((_, y) => y[..1], initial, (0, 1), 1e-8)
            },
            solve => Assert.Contains("y has, 2, but gave 1", Assert.Throws<ArgumentException>("slope", solve).Message));
    }

    [Fact]
    public void SolveAdaptively_WhenItNeedsTooManySteps_ThrowsCalculationException()
    {
        // this settles at 1 within 1e-5, but a step much longer than 3e-6 would still make it swing further and further
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveAdaptively(
            (_, y) => 1e6 * (1 - y), initial: 0, range: (0, 1), tolerance: 1e-6));

        Assert.Contains("after 100000 steps", error.Message);
        Assert.Contains("use SolveStiff", error.Message);
    }

    [Fact]
    public void SolveAdaptively_WhenAnArgumentIsNotUsable_NamesIt()
    {
        void Solve(double initial = 1, double from = 0, double to = 1, double tolerance = 1e-6) =>
            DifferentialEquation.SolveAdaptively((_, y) => y, initial, (from, to), tolerance);

        Assert.Throws<ArgumentOutOfRangeException>("initial", () => Solve(initial: double.NaN));
        var noStart = Assert.Throws<ArgumentOutOfRangeException>("range", () => Solve(from: double.NaN));
        Assert.Contains("both ends of range must be finite", noStart.Message);
        Assert.Throws<ArgumentOutOfRangeException>("range", () => Solve(to: double.NaN));
        var tooLong = Assert.Throws<ArgumentOutOfRangeException>("range", () => Solve(from: -1e308, to: 1e308));
        Assert.Contains("from -1E+308 to 1E+308 overflows", tooLong.Message);
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => Solve(tolerance: 0));
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => Solve(tolerance: double.NaN));

        Assert.Throws<ArgumentException>("initial", () => DifferentialEquation.SolveAdaptively(
            (_, y) => y, new Vector<double>(0), range: (0, 1), tolerance: 1e-6));
    }
}
