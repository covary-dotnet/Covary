using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>
/// The solution of a differential equation follows its closed form, in any units and in both directions of time, and
/// takes no more steps than a smooth curve needs.
/// </summary>
/// <remarks>
/// The tolerance is for one step, and the errors of the steps add up, so most rules allow 10 to 200 times as much. The
/// usual error is far below that, so other rounding on another processor does not matter. In units below 1 the
/// tolerance shrinks with y.
/// <para>
/// Only the rules for boundary values have a slope that depends on t. No slope jumps in the middle of a range, and no
/// rule notices if a small value is judged by the size of a larger one beside it.
/// </para>
/// </remarks>
public class DifferentialEquationRules
{
    [Fact]
    public void Solve_ForALinearSystem_FollowsTheTaylorSeriesOfEachMode() =>
        Property.ForAll(LinearSystem.Draw(fastest: 1), Generate.Between(1, 60), (system, steps) =>
        {
            Property.Cover(system.Fastest > 3 * steps, 5, "steps too long to settle");
            var path = DifferentialEquation.Solve((_, y) => system.Slope(y), system.Start, (0, system.Length), steps);

            Assert.Equal(steps + 1, path.Times.Length);
            Assert.Equal(system.Length, path.Times[^1]);
            Assert.InRange(
                LargestError(path.Values[^1], system.ValueAfterSteps(steps)), 0, 4e-12 * LargestSize(path));
        }).CheckOn(200);

    [Fact]
    public void SolveAdaptivelyAndSolveStiff_ForALinearSystem_FollowTheSumOfItsModes() =>
        Property.ForAll(LinearSystem.Draw(fastest: 9), system =>
        {
            Property.Cover(system.Fastest > 1e6, 20, "very stiff");
            Property.Cover(system.Modes.Any(mode => mode.Eigenvalue == 0), 10, "a sum that never changes");
            var tolerance = system.Tolerance * system.Unit;
            var turns = system.Modes.Sum(mode => mode.Turn);
            var calls = 0;
            Vector<double> Slope(double t, Vector<double> y)
            {
                calls++;
                return system.Slope(y);
            }

            // SolveStiff adds up 6 results with weights of up to 130 and both signs, so a step can round by about 300
            // times the 1e-16 of a double, and this leaves room for 1000 steps. A step also solves equations with a
            // condition number of up to Fastest, which magnifies rounding by as much
            var rounding = 2e-14 * (2000 + system.Fastest);
            var stiff = DifferentialEquation.SolveStiff(Slope, system.Start, (0, system.Length), tolerance);
            AssertFollows(stiff, tolerances: 8 + 2 * turns);
            if (2e-14 * system.Fastest < system.Tolerance)
            {
                Assert.InRange(calls, 0, 100 * (200 + (5 + turns) * Math.Pow(system.Tolerance, -1 / 6.0)));
            }

            if (system.Fastest > 100) return;

            calls = 0;
            var path = DifferentialEquation.SolveAdaptively(Slope, system.Start, (0, system.Length), tolerance);
            AssertFollows(path, tolerances: 2 * (1 + system.Fastest));
            var steps = 100 + system.Fastest * Math.Max(1, Math.Pow(1e-3 / system.Tolerance, 0.2));
            Assert.InRange(calls, 0, 7 * 2.5 * steps);

            void AssertFollows(Trajectory<Vector<double>> path, double tolerances)
            {
                var size = LargestSize(path);
                var allowed = tolerances * tolerance * Math.Max(1, size) + rounding * size;
                foreach (var (t, y) in path.Times.Zip(path.Values))
                {
                    Assert.InRange(LargestError(y, system.ValueAt(t)), 0, allowed);
                }

                var between = 0.37 * system.Length;
                Assert.InRange(LargestError(path.At(between), system.ValueAt(between)), 0, allowed);
            }
        }).CheckOn(30);

    [Fact]
    public void SolveAdaptivelyAndSolveStiff_HoweverSlopeIsWritten_FollowTheClosedForm() =>
        Property.ForAll(KnownCurve.Draw(slowest: -2, fastest: 9), curve =>
        {
            Property.Cover(curve.Rate > 1e6, 20, "very stiff");
            Property.Cover(curve.Start == 0, 10, "starts at 0");
            Property.Cover(curve.Unit > 1e6, 10, "a very large y");
            var tolerance = curve.Tolerance * Math.Min(1, curve.Unit);
            var (start, range) = (curve.Start * curve.Unit, (0, curve.Length));

            // what leaves y goes into a second value, so their sum has to stay the same. y settles and forgets its
            // errors, and the second value adds them up
            var stiff = DifferentialEquation.SolveStiff(
                (_, y) => [curve.Slope(y[0]), -curve.Slope(y[0])], [start, 0], range, tolerance);
            AssertFollows(stiff.Times, [.. stiff.Values.Select(y => y[0])], tolerances: 50);
            AssertFollows(stiff.Times, [.. stiff.Values.Select(y => start - y[1])], tolerances: 100);

            // where y stays balanced at 0, a step of 1, 2, ... or 6 times 1 / Rate can have no answer, and the next try
            // is 5 times shorter. From 5 / Rate that happens twice, so each of the usual 100 steps becomes 25
            var balanced = curve is { Bend: Bend.Logistic, Start: 0 };
            Assert.InRange(
                stiff.Times.Length, 0, (balanced ? 2600 : 600) + 10 * Math.Pow(curve.Tolerance, -1 / 6.0));

            if (curve.Rate > 100) return;

            var path = DifferentialEquation.SolveAdaptively((_, y) => curve.Slope(y), start, range, tolerance);
            AssertFollows(path.Times, path.Values, tolerances: 30);
            Assert.InRange(path.Times.Length, 0, 200 + 10 * Math.Pow(curve.Tolerance, -1 / 5.0));

            void AssertFollows(double[] times, double[] values, double tolerances)
            {
                var allowed = tolerances * tolerance * Math.Max(1, values.Max(Math.Abs));
                foreach (var (t, y) in times.Zip(values))
                {
                    Assert.InRange(Math.Abs(y - curve.ValueAt(t)), 0, allowed);
                }
            }
        }).CheckOn(40);

    [Fact]
    public void SolveStiff_WhenAValueDiesAwayInARootALogOrASign_GivesTheAreaUnderIt() =>
        Property.ForAll(DyingValue.Draw, dying =>
        {
            Property.Cover(dying.Rate > 1e6, 20, "very stiff");
            Property.Cover(dying.Start > 1e6, 20, "starts very large");
            Property.Cover(dying.Start == 0, 5, "starts at 0");

            // once y has died away, rounding decides its sign, so the remarks say to end before that
            Func<double, Vector<double>, bool>? until = dying is { Inside: Inside.Sign, Start: > 0 }
                ? (t, y) => y[0] < 1e-12 || t >= dying.Length
                : null;
            var path = DifferentialEquation.SolveStiff(
                (_, y) => dying.Slope(y), [dying.Start, 0], (0, dying.Length), dying.Tolerance, until);

            // y can be off by the tolerance, and then its root by root(tolerance), while y dies. The log stops falling
            // in the middle of a step, and no tolerance notices that corner. It has cost up to 5e-6 of the area
            var missed = dying.Inside switch
            {
                Inside.Root => Math.Sqrt(dying.Tolerance) / dying.Rate,
                Inside.Log => 1e-4,
                _ => 0
            };
            var rounding = 1e-11; // a thousand steps or more, which each round z
            var allowed = (20 * dying.Tolerance + missed + rounding) * Math.Max(1, LargestSize(path, 1));
            foreach (var (t, y) in path.Times.Zip(path.Values))
            {
                Assert.InRange(
                    Math.Abs(y[0] - dying.YAt(t)), 0, 20 * dying.Tolerance * Math.Max(1, dying.Start));
                Assert.InRange(Math.Abs(y[1] - dying.AreaAt(t)), 0, allowed);
            }

            Assert.InRange(path.Times.Length, 0, 200 + 40 * Math.Pow(dying.Tolerance, -1 / 6.0));
        }).CheckOn(60);

    [Fact]
    public void SolveAdaptivelyAndSolveStiff_WhenEndedAtEachJump_FindWhenAndWhereItIs() =>
        Property.ForAll(Thermostat.Draw(slowest: -3, fastest: 9), Generate.Boolean(), (room, isStiff) =>
        {
            Property.Cover(room.Legs.Count(leg => !leg.ByTime) > 1, 20, "until more than once");
            var tolerance = room.Tolerance * Math.Min(1, room.Unit);
            var solve = isStiff
                ? (Solver)DifferentialEquation.SolveStiff
                : DifferentialEquation.SolveAdaptively;

            var (time, y) = (0.0, 0.0);
            var (exactTime, exact, slowest) = (0.0, 0.0, double.PositiveInfinity);
            foreach (var leg in room.Legs)
            {
                // what is left dies away as exp(-Rate * t), so a share of 1 - 1/e takes 1 / Rate
                var target = leg.Target * room.Unit;
                var end = exact + leg.Share * (target - exact);
                var duration = -Math.Log(1 - leg.Share) / room.Rate;
                Func<double, double, bool> until =
                    target > exact ? (_, value) => value > end : (_, value) => value < end;

                var path = solve(
                    (_, value) => -room.Rate * (value - target),
                    y,
                    (time, time + (leg.ByTime ? 1 : 5) * duration),
                    tolerance,
                    leg.ByTime ? null : until);

                (time, y) = (path.Times[^1], path.Values[^1]);
                (exactTime, exact) = (exactTime + duration, end);
                slowest = Math.Min(slowest, Math.Abs(target - end) * room.Rate);

                // where y passes end slowly, a small error in y moves the time more
                var allowed = 10 * tolerance * Math.Max(1, 50 * room.Unit);
                Assert.InRange(Math.Abs(y - exact), 0, allowed);
                Assert.InRange(Math.Abs(time - exactTime), 0, allowed / slowest);
            }
        }).CheckOn(100);

    private delegate Trajectory<double> Solver(
        Func<double, double, double> slope,
        double initial,
        (double From, double To) range,
        double tolerance,
        Func<double, double, bool>? until = null);

    [Fact]
    public void SolveBoundaryValues_WhenTheCurveIsChosenFirst_FindsItFromAGuessOfZero() =>
        Property.ForAll(SupportedCurve.Draw, rod =>
        {
            Property.Cover(rod.Stiffness >= 100, 10, "stiff springs");
            Property.Cover(rod.Spring != Spring.Straight, 40, "not linear");
            Property.Cover(rod.Stiffness < 0, 5, "almost swings by itself");
            Property.Cover(rod.Factor < 1e-6, 10, "a condition with a tiny factor");
            var tolerance = rod.Tolerance * Math.Min(1, rod.Unit);
            var path = DifferentialEquation.SolveBoundaryValues(
                rod.Slope, rod.Conditions, _ => [0, 0], (0, rod.Length), tolerance);

            // it stops once halving every interval moves y by the tolerance, and about 1/15 of that is left
            for (var j = 0; j < 2; j++)
            {
                var allowed = 0.25 * tolerance * Math.Max(1, LargestSize(path, j));
                foreach (var (t, y) in path.Times.Zip(path.Values))
                {
                    Assert.InRange(Math.Abs(y[j] - rod.ValueAt(t)[j]), 0, allowed);
                }
            }
        }).CheckOn(20, turns: 2);

    [Fact]
    public void SolveBoundaryValues_WhenOnlyASmallLeakDecidesY_FindsTheLine() =>
        Property.ForAll(
            HardNumbers.Positive(-9, 0),
            HardNumbers.Positive(-12, 12),
            from unit in HardNumbers.Unit from level in Generate.Between(-9, 9) select (unit, level),
            (leak, factor, line) =>
            {
                var (unit, level) = line;

                // y = level + 2 * t, in some unit. Rounding moves y by about 1e-15 / leak
                Property.Cover(leak < 1e-6, 20, "a very small leak");
                var tolerance = Math.Max(1e-8, 1e-12 / leak) * Math.Min(1, unit);
                var path = DifferentialEquation.SolveBoundaryValues(
                    (_, y) => [y[1], 0],
                    (start, end) =>
                        [start[1] - 2 * unit, factor * (end[1] - 2 * unit + leak * (start[0] - level * unit))],
                    _ => [0, 0],
                    (0, 1),
                    tolerance);

                var allowed = tolerance * Math.Max(1, 11 * unit);
                Assert.InRange(Math.Abs(path.At(0)[0] - level * unit), 0, allowed);
                Assert.InRange(Math.Abs(path.At(0.7)[0] - (level + 1.4) * unit), 0, allowed);
            }).CheckOn(100);

    [Fact]
    public void SolveBoundaryValues_WhenTheToleranceNeedsManyIntervals_StopsAtAHundredThousand()
    {
        Assert.SkipWhen(Rules.TurnAtNight is null, "This takes seconds, so it runs at night");

        // 160 waves of sin(1000 * t). A tolerance of 1e-8 takes 84,000 intervals. The error falls with the 4th power of
        // their length, so 1e-9 needs about 1.8 times as many
        Trajectory<Vector<double>> Solve(double tolerance) => DifferentialEquation.SolveBoundaryValues(
            (t, _) => [1000 * Math.Cos(1000 * t)], (start, _) => [start[0]], _ => [0], (0, 1), tolerance);

        Assert.Equal(Math.Sin(1000), Solve(1e-8).Values[^1][0], 1e-8);
        var error = Assert.Throws<CalculationException>(() => Solve(1e-9));
        Assert.StartsWith("The tolerance needs more than 100000 intervals", error.Message);
    }

    private static double LargestError(Vector<double> y, double[] exact) =>
        exact.Select((value, i) => Math.Abs(y[i] - value)).Max();

    private static double LargestSize(Trajectory<Vector<double>> path) =>
        path.Values.Max(y => y.ToArray().Max(Math.Abs));

    private static double LargestSize(Trajectory<Vector<double>> path, int j) =>
        path.Values.Max(y => Math.Abs(y[j]));
}
