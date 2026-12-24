using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class DifferentialEquationStiffTests
{
    [Fact]
    public void SolveStiff_WhenAPartSettlesFast_NeedsFewSteps()
    {
        // y is 1 after 0.00001, where SolveAdaptively needs steps of 0.000003 to the end
        var path = DifferentialEquation.SolveStiff((_, y) => 1e6 * (1 - y), initial: 0, range: (0, 1), 1e-8);

        Assert.Equal(1, path.Values[^1], 1e-12);
        Assert.Equal(1 - Math.Exp(-1), path.At(1e-6), 1e-8);
        Assert.InRange(path.Times.Length, 100, 200);
    }

    [Fact]
    public void SolveStiff_WhenAValueDiesAway_GivesZero() =>
        Assert.Equal(0, DifferentialEquation.SolveStiff((_, y) => -y, 1, range: (0, 5000), 1e-8).Values[^1], 1e-300);

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-8)]
    [InlineData(1e-12)]
    public void SolveStiff_WhenAValueSettlesAtZero_NeedsFewStepsHoweverSlopeIsWritten(double tolerance)
    {
        // (1 + y)^2 - 1 = y * (2 + y), but 1 + y rounds away what is left of y
        var square = DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * ((1 + y) * (1 + y) - 1), initial: 1, range: (0, 10), tolerance);
        var product = DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * y * (2 + y), initial: 1, range: (0, 10), tolerance);

        Assert.Equal(0, square.Values[^1], 1e-15);
        Assert.InRange(square.Times.Length, 100, 1.1 * product.Times.Length);

        // y / (2 + y) = exp(-2e6 * t) / 3, which is 1 / (3 * e) at 5e-7
        Assert.Equal(2 / (3 * Math.E - 1), square.At(5e-7), 100 * tolerance);
    }

    [Theory]
    [InlineData(0.2, 1e-8)]
    [InlineData(0.099, 1e-8)]
    [InlineData(1e-7, 1e-8)]
    [InlineData(-1e-7, 1e-8)]
    [InlineData(1e-12, 1e-8)]
    [InlineData(1e-9, 1e-12)]
    public void SolveStiff_WhenAValueSettlesNearZero_NeedsFewSteps(double end, double tolerance)
    {
        // y' = -1e6 * (exp(y) - exp(end)) stops falling at end
        var path = DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * (Math.Exp(y) - Math.Exp(end)), initial: 1, range: (0, 10), tolerance);

        Assert.Equal(end, path.Values[^1], 1e-15);
        Assert.InRange(path.Times.Length, 100, 400);
    }

    [Theory]
    [InlineData(3, 1e-12)]
    [InlineData(20, 1e-12)]
    [InlineData(1.7, 1e-13)]
    public void SolveStiff_WhenRoundingIsLargeBesideTheTolerance_NeedsFewSteps(double c, double tolerance)
    {
        // (c + y)^2 rounds by about 1e-16 * c^2, so the larger c is, the more of y it hides
        var path = DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * ((c + y) * (c + y) - c * c) / c, initial: 1, range: (0, 10), tolerance);

        Assert.Equal(0, path.Values[^1], 1e-14);
        Assert.InRange(path.Times.Length, 100, 1000);
    }

    [Theory]
    [InlineData(293.15, 1e-10)]
    [InlineData(25_000, 1e-8)]
    public void SolveStiff_WhenAnotherSlopeIsLarge_NeedsFewSteps(double large, double tolerance)
    {
        // a small change of y[0] rounds away in the second slope, but not in the first
        var path = DifferentialEquation.SolveStiff(
            (_, y) => [-1e6 * (Math.Exp(y[0]) - 1), large + y[0] - y[1]], [1, large], range: (0, 10), tolerance);

        Assert.Equal(0, path.Values[^1][0], 1e-15);
        Assert.InRange(path.Times.Length, 100, 400);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-9)]
    public void SolveStiff_InOtherUnits_NeedsAsManySteps(double unit)
    {
        // the same curve in other units, with a tolerance in those units too
        int Steps(double u) => DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * u * (Math.Exp(y / u) - 1), initial: u, range: (0, 10), 1e-8 * u).Times.Length;

        Assert.InRange(Steps(unit), 0.9 * Steps(1), 1.1 * Steps(1));
    }

    [Fact]
    public void SolveStiff_WhenSlopeBendsAboveTheTolerance_NeedsFewSteps()
    {
        // exp(y / unit) bends by 5% within the tolerance, which is 1/20 of the unit
        const double unit = 2e-4;
        var path = DifferentialEquation.SolveStiff(
            (_, y) => -1e6 * unit * (Math.Exp(y / unit) - 1), initial: unit, range: (0, 10), 1e-5);

        Assert.Equal(0, path.Values[^1], 1e-15);
        Assert.InRange(path.Times.Length, 100, 200);
    }

    [Fact]
    public void SolveStiff_WhenSlopeBendsBelowTheTolerance_NeedsFewSteps()
    {
        // y / (K + y) is a half at y = K, which is 200 times smaller than the tolerance here
        var path = DifferentialEquation.SolveStiff(
            (_, y) => -10 * y / (5e-7 + Math.Abs(y)), initial: 0.003, range: (0, 10), 1e-4);

        Assert.InRange(path.Times.Length, 100, 500);
    }

    [Fact]
    public void SolveStiff_ForRandomDiodes_MatchesTheExactAnswer()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 50; trial++)
        {
            // two capacitors that empty through diodes, from -1 to 1 volts, and a slow meter that shows their sum
            var (a, b) = (Math.Pow(10, 6 * random.NextDouble()), Math.Pow(10, 6 * random.NextDouble()));
            var (first, second) = (2 * random.NextDouble() - 1, 2 * random.NextDouble() - 1);
            var path = DifferentialEquation.SolveStiff(
                (_, y) => [-a * (Math.Exp(y[0]) - 1), -b * (Math.Exp(y[1]) - 1), y[0] + y[1] - y[2]],
                [first, second, 0],
                range: (0, 10),
                tolerance: 1e-8);

            // for w = 1 - exp(-y), w' = exp(-y) * y' = -a * w, so w = w(0) * exp(-a * t)
            double Exact(double start, double rate, double t) =>
                -Math.Log(1 - (1 - Math.Exp(-start)) * Math.Exp(-rate * t));

            Assert.Equal(Exact(first, a, 1 / a), path.At(1 / a)[0], 1e-6);
            Assert.Equal(Exact(second, b, 1 / b), path.At(1 / b)[1], 1e-6);
            Assert.Equal(Exact(first, a, 10), path.Values[^1][0], 1e-6);
            Assert.Equal(Exact(second, b, 10), path.Values[^1][1], 1e-6);
            Assert.InRange(path.Times.Length, 100, 1000);
        }
    }

    [Theory]
    [InlineData(1, 0, 100)]
    [InlineData(-1, 0, -100)]
    public void SolveStiff_WhenAValueGrows_FollowsIt(double rate, double from, double to)
    {
        var path = DifferentialEquation.SolveStiff((_, y) => rate * y, initial: 1, (from, to), 1e-8);

        // about 700 steps, each with an error of up to 1e-8 of y
        Assert.Equal(1, path.Values[^1] / Math.Exp(100), 1e-6);
    }

    [Fact]
    public void SolveStiff_WhenItStartsBalanced_StaysThere()
    {
        // y would grow from any other value. The steps reach a length of 1, where I - h * J is 0
        var path = DifferentialEquation.SolveStiff((_, y) => y, initial: 0, range: (0, 100), 1e-8);

        Assert.Equal(0, path.Values[^1]);
    }

    [Fact]
    public void SolveStiff_WhenGrowthIsFarShorterThanAStep_SeesIt()
    {
        // it grows from 0.00001 to 1 within about 0.00003, and a first step of 0.01 would land at 0
        var path = DifferentialEquation.SolveStiff((_, y) => 1e6 * y * (1 - y), initial: 1e-5, range: (0, 1), 1e-8);

        Assert.Equal(1, path.Values[^1], 1e-12);
    }

    [Fact]
    public void SolveStiff_WhenAPushStartsAFastSwing_DoesNotGiveItsMiddle()
    {
        // at rest until t = 5, and then it swings around 1 at 1e6 radians a second, too fast to follow to the end
        // this takes all of the 100,000 steps
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (t, y) => [1e6 * y[1], -1e6 * (y[0] - (t > 5.01 ? 1 : 0))],
            [0, 0],
            range: (0, 10),
            tolerance: 1e-6));

        Assert.Contains("after 100000 steps", error.Message);
        Assert.Contains("follow every swing", error.Message);
        Assert.Contains("slope jumps as y passes a value", error.Message);
    }

    [Fact]
    public void SolveStiff_WhenAPartFollowsAnother_KeepsLongSteps()
    {
        var path = DifferentialEquation.SolveStiff(
            (t, y) => -1000 * (y - Math.Cos(t)), initial: 1, range: (0, 10), 1e-8);

        // y = (k^2 * cos(t) + k * sin(t)) / (k^2 + 1) for k = 1000, once the start has died away
        Assert.Equal((1e6 * Math.Cos(10) + 1000 * Math.Sin(10)) / (1e6 + 1), path.Values[^1], 1e-8);
        Assert.InRange(path.Times.Length, 100, 300);
    }

    [Fact]
    public void SolveStiff_WhenAHeaterSwitchesOn_FindsTheJump()
    {
        // the slope is 1 and then 10, wherever in a step it jumps
        for (var on = 0.1; on < 1.9; on += 0.0523)
        {
            var path = DifferentialEquation.SolveStiff((t, _) => t >= on ? 10 : 1, initial: 0, range: (0, 2), 1e-8);

            Assert.Equal(on + 10 * (2 - on), path.Values[^1], 1e-5);
        }
    }

    [Fact]
    public void SolveStiff_WhenAFastSensorFollowsASwitch_GetsPastTheJump()
    {
        // the sensor is at 1 within 1e-7 of the switch, and doubles near 10 are 2e-15 apart
        for (var on = 0.1; on < 9.9; on += 0.523)
        {
            var path = DifferentialEquation.SolveStiff(
                (t, y) => -1e8 * (y - (t >= on ? 1 : 0)), initial: 0, range: (0, 10), 1e-8);

            Assert.Equal(1, path.Values[^1], 1e-8);
        }
    }

    [Fact]
    public void SolveStiff_WhenSlopeJumpsAsYPassesAValue_NeedsUntil()
    {
        static double Slope(double t, double y) => y >= 1 ? 10 : 1;

        var first = DifferentialEquation.SolveStiff(Slope, 0, range: (0, 2), 1e-8, until: (_, y) => y >= 1);
        var second = DifferentialEquation.SolveStiff(Slope, first.Values[^1], range: (first.Times[^1], 2), 1e-8);

        // 1 after a second, and then 10 more
        Assert.Equal(11, second.Values[^1], 1e-11);
    }

    // SciPy 1.18, solve_ivp with Radau, the exact Jacobian, rtol = 1e-12 and atol = 1e-22
    [Theory]
    [InlineData(1e4, 0.10730042853780, 4.80016697257e-07, 0.89269909144550)]
    [InlineData(1e11, 2.083340149699e-08, 8.33336077033e-14, 0.99999997916651)]
    public void SolveStiff_ForTheReactionsOfRobertson_MatchesSciPy(double to, double a, double b, double c)
    {
        // a slowly becomes b, two of b quickly become b and c, and b with c becomes a again
        var path = DifferentialEquation.SolveStiff(
            (_, y) =>
            {
                var (slow, fast, back) = (0.04 * y[0], 3e7 * y[1] * y[1], 1e4 * y[1] * y[2]);
                return [back - slow, slow - back - fast, fast];
            },
            [1, 0, 0],
            range: (0, to),
            tolerance: 1e-10);

        Assert.Equal(1, path.Values[^1][0] / a, 1e-6);
        Assert.Equal(1, path.Values[^1][1] / b, 1e-6);
        Assert.Equal(c, path.Values[^1][2], 1e-10);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-5)]
    [InlineData(1e-8)]
    public void SolveStiff_ForTheReactionsOfRobertson_KeepsTheAmountWithALargeTolerance(double tolerance)
    {
        // b is far below these tolerances. Nothing is made or lost, so a + b + c stays 1
        var path = DifferentialEquation.SolveStiff(
            (_, y) =>
            {
                var (slow, fast, back) = (0.04 * y[0], 3e7 * y[1] * y[1], 1e4 * y[1] * y[2]);
                return [back - slow, slow - back - fast, fast];
            },
            [1, 0, 0],
            range: (0, 1e11),
            tolerance);

        Assert.Equal(1, path.Values[^1][0] + path.Values[^1][1] + path.Values[^1][2], 1e-10);
        Assert.Equal(2.0833e-8, path.Values[^1][0], tolerance);
    }

    [Fact]
    public void SolveStiff_ForTheOscillatorOfVanDerPol_MatchesSciPy()
    {
        // y creeps for about 800, and then jumps to the other side almost at once
        var path = DifferentialEquation.SolveStiff(
            (_, y) => [y[1], 1000 * (1 - y[0] * y[0]) * y[1] - y[0]],
            [2, 0],
            range: (0, 2000),
            tolerance: 1e-8);

        // SciPy 1.18, solve_ivp with Radau, the exact Jacobian, rtol = 1e-10 and atol = 1e-13
        Assert.Equal(1.70616773217, path.Values[^1][0], 1e-7);
        Assert.Equal(-0.00089280970102, path.Values[^1][1], 1e-10);
    }

    [Fact]
    public void SolveStiff_ForAChainOfDecays_MatchesTheExactAnswer()
    {
        // A becomes B with a half-life of 1 minute, and B becomes C with one of 1,000 days
        var (a, b) = (Math.Log(2) / 60, Math.Log(2) / 86_400_000);
        var path = DifferentialEquation.SolveStiff(
            (_, y) => [-a * y[0], a * y[0] - b * y[1], b * y[1]],
            [1, 0, 0],
            range: (0, 86_400_000),
            tolerance: 1e-10);

        // A = exp(-a * t), B = a / (b - a) * (exp(-a * t) - exp(-b * t)) and C is the rest, from mpmath
        var afterAMinute = path.At(60);
        var afterTenDays = path.At(864_000);
        Assert.Equal(0.5, afterAMinute[0], 1e-10);
        Assert.Equal(0, afterTenDays[0], 1e-10);
        Assert.Equal(0.99309318508508, afterTenDays[1], 1e-10);
        Assert.Equal(0.50000034722246, path.Values[^1][1], 1e-10);
        Assert.Equal(0.49999965277754, path.Values[^1][2], 1e-10);
    }

    [Theory]
    [InlineData(600)]
    [InlineData(1e6)]
    public void SolveStiff_ForHeatInARod_MatchesTheExactAnswer(double to)
    {
        // 50 points of a rod of 1 m, with its ends at 100 and 20 degrees. Heat flows from each point to its neighbours
        const int points = 50;
        var flow = 1e-4 * 51 * 51;

        // one solution is a straight line plus a sine wave, which dies away at a rate of 4 * flow * sin(pi / 102)^2
        var rate = 4 * flow * Math.Pow(Math.Sin(Math.PI / 102), 2);
        Vector<double> Exact(double t) => Vector<double>.Create(points, i =>
            100 - 80 * (i + 1) / 51.0 - 60 * Math.Exp(-rate * t) * Math.Sin(Math.PI * (i + 1) / 51));

        var path = DifferentialEquation.SolveStiff(
            (_, y) => Vector<double>.Create(points, i =>
                flow * ((i == 0 ? 100 : y[i - 1]) - 2 * y[i] + (i == points - 1 ? 20 : y[i + 1]))),
            Exact(0),
            range: (0, to),
            tolerance: 1e-8);

        for (var i = 0; i < points; i++)
        {
            Assert.Equal(Exact(to)[i], path.Values[^1][i], 1e-8);
        }
    }

    [Fact]
    public void SolveStiff_ForRandomRates_MatchesTheExactAnswer()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 50; trial++)
        {
            // the sum and the difference of two decays, at rates from 0.001 to 1e6
            var a = Math.Pow(10, random.NextDouble() * 9 - 3);
            var b = Math.Pow(10, random.NextDouble() * 9 - 3);
            var path = DifferentialEquation.SolveStiff(
                (_, y) =>
                {
                    var (first, second) = ((y[0] + y[1]) / 2, (y[0] - y[1]) / 2);
                    return [-a * first - b * second, -a * first + b * second];
                },
                [2, 0],
                range: (0, 10),
                tolerance: 1e-8);

            Assert.Equal(Math.Exp(-10 * a) + Math.Exp(-10 * b), path.Values[^1][0], 1e-7);
            Assert.Equal(Math.Exp(-10 * a) - Math.Exp(-10 * b), path.Values[^1][1], 1e-7);
        }
    }

    [Fact]
    public void SolveStiff_WithUntil_EndsWhenItBecomesTrue()
    {
        // y' = -1000 * (y - t) settles at t - 0.001, so it passes 0.5 at 0.501
        var path = DifferentialEquation.SolveStiff(
            (t, y) => -1000 * (y - t), initial: 1, range: (0, 10), 1e-10, until: (t, y) => t > 0.1 && y > 0.5);

        Assert.Equal(0.501, path.Times[^1], 1e-9);
        Assert.Equal(0.5, path.Values[^1], 1e-12);
    }

    [Fact]
    public void SolveStiff_WhenAStepLeavesTheDomain_TriesAShorterOne()
    {
        // nothing slows the steps down until one of them goes below 0
        var path = DifferentialEquation.SolveStiff(
            (_, y) => y >= 0 ? -1 : double.NaN, initial: 1, range: (0, 60), 1e-8, until: (_, y) => y < 1e-6);

        Assert.Equal(1 - 1e-6, path.Times[^1], 1e-12);
    }

    [Fact]
    public void SolveStiff_WhenUntilNeverBecomesTrue_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => -y, initial: 1, range: (0, 10), 1e-8, until: (_, y) => y > 2));

        Assert.Contains("did not become true", error.Message);
    }

    [Fact]
    public void SolveStiff_WhenTheSolutionBlowsUp_ThrowsCalculationException()
    {
        // y = 1 / (1 - t)
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => y * y, initial: 1, range: (0, 2), 1e-8));

        Assert.Contains("too short at t = 1.0000", error.Message);
    }

    [Fact]
    public void SolveStiff_WhenSlopeHasNoValueBesideY_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => Math.Sqrt(1 - y), initial: 1, range: (0, 1), 1e-8));

        Assert.Contains("y[0] changes a little, to 1.00000001", error.Message);
    }

    [Fact]
    public void SolveStiff_WhenAValueSettlesBelowZeroInARoot_SaysWhatToDo()
    {
        Vector<double> Slope(Vector<double> y, double amount) => [-y[0], Math.Sqrt(amount)];
        Vector<double> initial = [1, 0];

        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => Slope(y, y[0]), initial, range: (0, 3000), 1e-8));
        var path = DifferentialEquation.SolveStiff(
            (_, y) => Slope(y, Math.Max(1e-300, y[0])), initial, range: (0, 3000), 1e-8);

        // the root is exp(-t / 2), and the area under it is 2
        Assert.Contains("Math.Max(1e-300, y) inside a root", error.Message);
        Assert.Equal(2, path.Values[^1][1], 1e-6);
    }

    [Fact]
    public void SolveStiff_WhenAValueSettlesAtZeroInALog_NeedsALimitAboveZero()
    {
        Vector<double> Slope(Vector<double> y, double smallest) =>
            [-y[0], Math.Log(Math.Max(smallest, y[0]))];
        Vector<double> initial = [1, 0];

        Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => Slope(y, 0), initial, range: (0, 3000), 1e-8));
        var path = DifferentialEquation.SolveStiff((_, y) => Slope(y, 1e-300), initial, range: (0, 3000), 1e-8);

        // the log is -t until it reaches L = log(1e-300) = -690.8, and stays there: -L^2 / 2 + L * (3000 + L)
        var limit = Math.Log(1e-300);
        Assert.Equal(1, path.Values[^1][1] / (-limit * limit / 2 + limit * (3000 + limit)), 1e-4);
    }

    [Theory]
    [InlineData(1e-5, 0.02)]
    [InlineData(1e-13, 1e-4)]
    public void SolveStiff_WhenSlopeBendsNearZero_MatchesTheExactAnswer(double tolerance, double share)
    {
        // log(y) bends within any move that is as long as y itself. The area under it is as in the test above
        var path = DifferentialEquation.SolveStiff(
            (_, y) => [-y[0], Math.Log(Math.Max(1e-300, y[0]))], [1, 0], range: (0, 3000), tolerance);

        var limit = Math.Log(1e-300);
        Assert.Equal(1, path.Values[^1][1] / (-limit * limit / 2 + limit * (3000 + limit)), share);
    }

    [Fact]
    public void SolveStiff_ForTheLogOfADyingValue_IsNeverWrong()
    {
        // log(y) falls from log(start) to L = log(1e-300) at a steady rate, and stays there. So the area under it is
        // L * end, and a triangle above that
        const double end = 3000;
        var limit = Math.Log(1e-300);
        var (wrong, refused) = (0, 0);
        foreach (var rate in new[] { 0.3, 1000 })
        {
            foreach (var start in new[] { 0, 1e-200, 1 - 1e-16, 1, 1 + 3e-16 })
            {
                var untilLimit = start == 0 ? 0 : (Math.Log(start) - limit) / rate;
                var area = limit * end + rate * untilLimit * untilLimit / 2;
                for (var digits = 6.0; digits < 10; digits += 1.3)
                {
                    try
                    {
                        var path = DifferentialEquation.SolveStiff(
                            (_, y) => [-rate * y[0], Math.Log(Math.Max(1e-300, y[0]))],
                            [start, 0],
                            range: (0, end),
                            tolerance: Math.Pow(10, -digits));
                        if (Math.Abs(path.Values[^1][1] / area - 1) > 0.001) wrong++;
                    }
                    catch (CalculationException)
                    {
                        refused++;
                    }
                }
            }
        }

        Assert.Equal((0, 0), (wrong, refused));
    }

    [Fact]
    public void SolveStiff_WhenTheLimitInALogIsTooSmall_SaysWhichToUse()
    {
        // y rounds to 0 long before double.Epsilon, 5e-324, so its log could be off by several percent
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveStiff(
            (_, y) => [-y[0], Math.Log(Math.Max(double.Epsilon, y[0]))], [1, 0], range: (0, 3000), 1e-8));

        Assert.Contains("Math.Max(1e-300, y)", error.Message);
    }

    [Theory]
    [InlineData(1e-306)]
    [InlineData(1e-312)]
    public void SolveStiff_WhenSlopeJumpsAtZeroJustBelowADyingValue_FollowsTheSideOfY(double left)
    {
        // y = exp(-1000 * t) stays above 0, so z' = 50 - 9 - z, and z = 41 * (1 - exp(-t))
        var end = -Math.Log(left) / 1000;
        var path = DifferentialEquation.SolveStiff(
            (_, y) => [-1000 * y[0], 50 - 9 * Math.Sign(y[0]) - y[1]], [1, 0], range: (0, end), 1e-8);

        Assert.Equal(41 * (1 - Math.Exp(-end)), path.Values[^1][1], 1e-6);
    }

    [Fact]
    public void SolveStiff_WhenSlopeJumpsAtZeroAndYDiesAway_NeedsUntil()
    {
        // the same for longer. Once y is small, go on from z alone, on the side where y stays
        var first = DifferentialEquation.SolveStiff(
            (_, y) => [-1000 * y[0], 50 - 9 * Math.Sign(y[0]) - y[1]],
            [1, 0],
            range: (0, 100),
            1e-8,
            until: (_, y) => y[0] < 1e-12);
        var second = DifferentialEquation.SolveStiff(
            (_, z) => 41 - z, first.Values[^1][1], range: (first.Times[^1], 100), 1e-8);

        Assert.Equal(41, second.Values[^1], 1e-6);
    }

    [Fact]
    public void SolveStiff_WhenSlopeIsNotSmoothAtTheStart_StillLeavesZero()
    {
        // jumps from 0 up to 4e19, where y then grows on a straight line, and roots, where it settles
        AssertEnds(100, y => y > 0 ? 10 : 1);
        AssertEnds(30, y => 5 - 2 * Math.Sign(y));
        AssertEnds(1e10, y => 2e9 - 1e9 * Math.Sign(y));
        AssertEnds(6e20, y => y > 0 ? 6e19 : 1e20);
        AssertEnds(4, y => 1e6 * (2 - Math.Sqrt(y)));
        AssertEnds(8, y => 1e4 * (2 - Math.Cbrt(y)));
        AssertEnds(1e-3, y => 1 - 2 * y / (1e-3 + y));

        static void AssertEnds(double expected, Func<double, double> slope)
        {
            var path = DifferentialEquation.SolveStiff((_, y) => slope(y), initial: 0, range: (0, 10), 1e-8);
            Assert.Equal(1, path.Values[^1] / expected, 1e-7);
        }
    }

    [Fact]
    public void SolveStiff_WhenSlopeReusesItsVector_GivesTheSamePath()
    {
        Vector<double> reused = [0, 0];
        Vector<double> Slope(double t, Vector<double> y)
        {
            (reused[0], reused[1]) = (y[1], -1000 * y[1] - y[0]);
            y[0] = double.NaN;
            return reused;
        }

        Vector<double> initial = [1, 0];
        var path = DifferentialEquation.SolveStiff(Slope, initial, range: (0, 1000), 1e-8);

        // y'' + 1000 * y' + y = 0 dies away at the rates 500 -+ root(250,000 - 1)
        var (slow, fast) = (1 / (500 + Math.Sqrt(249_999)), 500 + Math.Sqrt(249_999));
        Assert.Equal((fast * Math.Exp(-slow * 1000) - slow * Math.Exp(-fast * 1000)) / (fast - slow),
            path.Values[^1][0], 1e-8);
        Assert.Equal(1, initial[0]);
    }

    [Fact]
    public void SolveStiff_WhenAnArgumentIsWrong_ThrowsAndNamesIt()
    {
        static double Slope(double t, double y) => -y;

        Assert.Throws<ArgumentNullException>("slope", () => DifferentialEquation.SolveStiff(null!, 1.0, (0, 1), 1e-8));
        Assert.Throws<ArgumentOutOfRangeException>(
            "initial", () => DifferentialEquation.SolveStiff(Slope, double.NaN, (0, 1), 1e-8));
        Assert.Throws<ArgumentOutOfRangeException>(
            "range", () => DifferentialEquation.SolveStiff(Slope, 1, (0, double.PositiveInfinity), 1e-8));
        Assert.Throws<ArgumentOutOfRangeException>(
            "tolerance", () => DifferentialEquation.SolveStiff(Slope, 1, (0, 1), tolerance: 0));
    }
}
