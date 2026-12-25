using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class DifferentialEquationBoundaryValuesTests
{
    [Fact]
    public void SolveBoundaryValues_WhenASpringPassesTwoPoints_IsASine()
    {
        // y'' = -y is solved by a * sin(t) + b * cos(t). y(0) = 0 leaves the sine, and y(pi / 2) = 1 makes a = 1
        var path = DifferentialEquation.SolveBoundaryValues(
            slope: (t, y) => [y[1], -y[0]],
            conditions: (start, end) => [start[0], end[0] - 1],
            guess: t => [0, 0],
            range: (0, Math.PI / 2),
            tolerance: 1e-8);

        for (var i = 0; i <= 1000; i++)
        {
            var t = Math.PI / 2 * i / 1000;
            Assert.Equal(Math.Sin(t), path.At(t)[0], 1e-8);
            Assert.Equal(Math.Cos(t), path.At(t)[1], 1e-8);
        }

        for (var i = 0; i < path.Times.Length; i++)
            Assert.Equal(path.Values[i].AsSpan(), path.At(path.Times[i]).AsSpan());
    }

    [Fact]
    public void SolveBoundaryValues_WhenABeamRestsOnTwoSupports_SagsAsInTheTables()
    {
        // y'''' = load / stiffness, here 1. At a support there is no sag, y = 0, and no bending, y'' = 0
        var beam = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], y[2], y[3], 1],
            (start, end) => [start[0], start[2], end[0], end[2]],
            t => [0, 0, 0, 0],
            range: (0, 1),
            1e-8);

        // integrating four times gives (t - 2 * t^3 + t^4) / 24, which is 5 / 384 in the middle
        Assert.Equal(5 / 384.0, beam.At(0.5)[0], 1e-10);
        Assert.Equal((0.2 - 2 * 0.008 + 0.0016) / 24, beam.At(0.2)[0], 1e-10);
    }

    [Theory]
    [InlineData(1e-100, 1, 1e-110)]
    [InlineData(1e100, 1, 1e-8)]
    [InlineData(1, 1e-100, 1e-8)]
    [InlineData(1, 1e100, 1e-8)]
    public void SolveBoundaryValues_WhenTheUnitsAreFarFromOne_IsTheSameSine(
        double height, double time, double tolerance)
    {
        var path = Solve(
            (t, y) => [y[1] / time, -y[0] / time], (0, Math.PI / 2 * time), 0, height, tolerance: tolerance);

        Assert.Equal(Math.Sin(1), path.At(time)[0] / height, 1e-8);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(6)]
    public void SolveBoundaryValues_WhenACableHangsBetweenPoles_IsACatenary(double weight)
    {
        // weight / tension, here called weight, bends it: y'' = weight * root(1 + y'^2), solved by cosh(weight * t) /
        // weight + a constant. For 6 it is steep, and the first steps of Newton's method are too long and get halved
        var cable = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], weight * Math.Sqrt(1 + y[1] * y[1])],
            (start, end) => [start[0], end[0]],
            t => [0, 0],
            range: (-1, 1),
            1e-8);

        foreach (var t in new[] { -0.99, -0.3, 0, 0.71 })
        {
            var exact = (Math.Cosh(weight * t) - Math.Cosh(weight)) / weight;
            Assert.Equal(1, cable.At(t)[0] / exact, 1e-7);
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenTheGuessIsTheAnswer_KeepsIt() =>
        Assert.Equal([0, 0], Solve((t, y) => [y[1], y[0]], (0, 1), start: 0, end: 0).At(0.4).AsSpan());

    [Theory]
    [InlineData(10)]
    [InlineData(100)]
    [InlineData(10_000)]
    public void SolveBoundaryValues_WhenAnErrorAtTheStartWouldGrow_StaysExact(double rate)
    {
        // a rod that loses heat to the air, with both ends at 1: y'' = rate^2 * y. From the start to the end, a wrong
        // slope would grow e^rate times
        var rod = Solve((t, y) => [y[1], rate * rate * y[0]], (0, 1), start: 1, end: 1);

        foreach (var t in new[] { 0, 0.5 / rate, 1 / rate, 0.1, 0.5, 0.97, 1 - 1 / rate })
        {
            var exact = (Math.Exp(-rate * t) + Math.Exp(-rate * (1 - t))) / (1 + Math.Exp(-rate));
            Assert.Equal(exact, rod.At(t)[0], 1e-8);
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenSmallMissesAreMagnified_StillMeetsTheTolerance()
    {
        // sin(t) is almost 0 again at the end, so a tiny shift of the wave changes its height by a large share
        // without the last check, on halved intervals, the height would be wrong by 3e-6 of itself
        var end = Math.PI - 1e-4;
        var path = Solve((t, y) => [y[1], -y[0]], (0, end), 0, 1);

        Assert.Equal(1, path.At(1.5)[0] * Math.Sin(end) / Math.Sin(1.5), 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenEverythingHappensInAThinLayer_FindsIt()
    {
        // y'' = 10^5 * y' is 0 nearly everywhere, and rises to 1 within 0.0001 of the end, as e^(10^5 * (t - 1))
        var path = Solve((t, y) => [y[1], 1e5 * y[1]], (0, 1), start: 0, end: 1);

        Assert.Equal(0, path.At(0.99)[0], 1e-8);
        Assert.Equal(Math.Exp(-1), path.At(1 - 1e-5)[0], 1e-8);
        Assert.Equal(Math.Exp(-0.1), path.At(1 - 1e-6)[0], 1e-8);
    }

    [Theory]
    [InlineData(1000, 0.69264802233)]
    [InlineData(10_000, 0.32906250836)]
    [InlineData(100_000, 0.03605866873)]
    public void SolveBoundaryValues_WhenYDiesAwayBesideOne_MatchesTheIntegral(double k, double expected)
    {
        // y'' = k * (exp(y) - 1), and y falls so far that exp(y) rounds to 1
        var calls = 0;
        var path = DifferentialEquation.SolveBoundaryValues(
            (_, y) =>
            {
                calls++;
                return [y[1], k * (Math.Exp(y[0]) - 1)];
            },
            (start, end) => [start[0] - 1, end[0]],
            guess: t => [1 - t, -1],
            range: (0, 1),
            tolerance: 1e-10);

        // times y', and integrated: y' = -root(2 * k * (exp(y) - 1 - y)). So 0.01 is the integral of -1 / y' from y to
        // 1, which mpmath solved for y
        Assert.Equal(expected, path.At(0.01)[0], 1e-10);
        Assert.InRange(calls, 1, 140_000);
    }

    [Fact]
    public void SolveBoundaryValues_WhenYIsZeroUnderARoot_FindsTheCurve()
    {
        // y'' = 10 * root(|y|), and a root has no finite derivative at 0, where y starts
        var path = Solve((t, y) => [y[1], 10 * Math.Sqrt(Math.Abs(y[0]))], (0, 1), 0, 1, guess: t => [t, 1]);

        // times y', and integrated: y' = root(c + 40 / 3 * y^1.5). mpmath solved for c and then for y
        Assert.Equal(0.0872966605528, path.At(0.5)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenTheGuessIsZeroBesideALargeNumber_FindsTheCurve()
    {
        // y'' = 9 * y is solved by sinh(3 * t) / sinh(3), and a million hides 1e-10 of y
        var path = Solve((t, y) => [y[1], 9 * (1e6 + y[0] - 1e6)], (0, 1), 0, 1);

        Assert.Equal(Math.Sinh(1.5) / Math.Sinh(3), path.At(0.5)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenThereAreTwoSolutions_FindsTheOneNearTheGuess()
    {
        // Bratu's equation, y'' = -r * e^y with y = 0 at both ends, for heat that makes a reaction faster
        // y = 2 * ln(cosh(a / 4)) in the middle, where a = root(2r) * cosh(a / 4). The two a for r = 1 are from mpmath
        var low = Solve((t, y) => [y[1], -Math.Exp(y[0])], (0, 1), start: 0, end: 0);
        // a guess of height 10 is so far off that without halved steps there would be no answer
        var high = Solve((t, y) => [y[1], -Math.Exp(y[0])], (0, 1), 0, 0, t => [40 * t * (1 - t), 40 - 80 * t]);

        Assert.Equal(0.140539214400471798, low.At(0.5)[0], 1e-8);
        Assert.Equal(4.09146724618926032, high.At(0.5)[0], 1e-8);
    }

    [Theory]
    [InlineData(3.52)]
    [InlineData(10)]
    public void SolveBoundaryValues_WhenThereIsNoSolution_Throws(double r)
    {
        // above r = 3.5138 the reaction runs away
        var error = Assert.Throws<CalculationException>(
            () => Solve((t, y) => [y[1], -r * Math.Exp(y[0])], (0, 1), start: 0, end: 0));

        Assert.Contains("There may be no solution", error.Message);

        // every a * sin(t) is 0 again at pi, and never 1
        Assert.Throws<CalculationException>(() => Solve((t, y) => [y[1], -y[0]], (0, Math.PI), start: 0, end: 1));
    }

    [Fact]
    public void SolveBoundaryValues_WhenAnEasierPathIsTheGuess_ReachesAHarderOne()
    {
        // Troesch's problem, y'' = n * sinh(n * y), which grows without limit for most first slopes
        Trajectory<Vector<double>>? path = null;
        foreach (var n in new[] { 2.0, 5, 10 })
        {
            path = Solve(
                (t, y) => [y[1], n * Math.Sinh(n * y[0])], (0, 1), 0, 1, path is null ? t => [t, 1] : path.At);
        }

        // y'(0) for n = 10, from the integral of 1 / y' over y, which has to be 1, in mpmath
        Assert.Equal(0.000358337784630813690, path!.At(0)[1], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenAConstantIsUnknown_FindsItAsOneMoreValue()
    {
        // a string that is fixed at 0 and 1: y'' = -k * y has a solution other than 0 if k = pi^2, 4 * pi^2, ...
        // k never changes, so its slope is 0. The third condition, y'(0) = 1, picks a size
        var wave = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], -y[2] * y[0], 0],
            (start, end) => [start[0], end[0], start[1] - 1],
            t => [t * (1 - t), 1 - 2 * t, 8],
            range: (0, 1),
            1e-8);

        Assert.Equal(Math.PI * Math.PI, wave.At(0.3)[2], 1e-7);
        Assert.Equal(1 / Math.PI, wave.At(0.5)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenAConditionLinksBothEnds_RepeatsAfterEveryPeriod()
    {
        // y' = sin(t) - y settles into (sin(t) - cos(t)) / 2, the only solution that ends where it starts
        var path = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [Math.Sin(t) - y[0]], (start, end) => [end[0] - start[0]], t => [0], (0, 2 * Math.PI), 1e-8);

        foreach (var t in new[] { 0, 1, 2.5, 6 })
            Assert.Equal((Math.Sin(t) - Math.Cos(t)) / 2, path.At(t)[0], 1e-8);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-6)]
    [InlineData(1e-8)]
    [InlineData(1e-9)]
    [InlineData(1e-10)]
    public void SolveBoundaryValues_WhenAConditionHardlyDependsOnY_StillFindsIt(double leak)
    {
        // y'' = 0 with a slope of 1 all along, so the second condition leaves leak * (y(0) - 3) = 0. The third value
        // has e^(100,000 * w) = 2 and nothing to do with the leak, but is far off after a move of 0.0001
        foreach (var guess in new[] { 0.0, 1, 1000 })
        {
            var path = DifferentialEquation.SolveBoundaryValues(
                (t, y) => [y[1], 0, 0],
                (start, end) => [start[1] - 1, end[1] - 1 + leak * (start[0] - 3), Math.Exp(1e5 * start[2]) - 2],
                t => [guess, 0, 0],
                range: (0, 1),
                1e-6);

            Assert.Equal(Math.Log(2) / 1e5, path.At(0)[2], 1e-6);
            Assert.Equal(3, path.At(0)[0], 1e-6);
            Assert.Equal(3.5, path.At(0.5)[0], 1e-6);
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenLargeTermsCancelAtTheGuess_StillFindsTheLine()
    {
        // at y = 0 the second condition is -200,000 + 0.4 * 500,000 = 0, and both terms hide a short move of y. The
        // line has y' = 200,000, which leaves y(0) = -500,000
        var line = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], 0],
            (start, end) => [start[1] - 2e5, end[1] - 2e5 + 0.4 * (start[0] + 5e5)],
            t => [0, 0],
            range: (0, 1),
            1e-8);

        Assert.Equal(-500_000, line.At(0)[0], 1e-2);
        Assert.Equal(-300_000, line.At(1)[0], 1e-2);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e5)]
    public void SolveBoundaryValues_WhenGroundWaterLeaksAway_FindsThePressureInPascal(double guess)
    {
        // a flow of 1e-4 = -1e-9 * p' comes in at the left, so p' = -1e5. It leaks out as 1e-9 * (p - 1e5) at the
        // right, so p = 200,000 there and 300,000 at the left
        var pressure = DifferentialEquation.SolveBoundaryValues(
            (x, p) => [p[1], 0],
            (left, right) => [1e-9 * left[1] + 1e-4, 1e-9 * right[1] + 1e-9 * (right[0] - 1e5)],
            x => [guess, 0],
            range: (0, 1),
            1e-6);

        Assert.Equal(300_000, pressure.At(0)[0], 1e-3);
        Assert.Equal(200_000, pressure.At(1)[0], 1e-3);
    }

    [Theory]
    [InlineData(1e-12, 1)]
    [InlineData(3e-9, 3e-9)]
    [InlineData(1, 1e-9)]
    [InlineData(1e12, 1e-12)]
    [InlineData(1e12, 1e12)]
    public void SolveBoundaryValues_WhenAConditionIsMultiplied_GivesTheSameAnswer(double first, double second)
    {
        // the sine from 0 to 1, and a third value w with e^w = 2, which overflows if w moves far
        var path = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], -y[0], 0],
            (start, end) => [first * start[0], second * (end[0] - 1), Math.Exp(start[2]) - 2],
            t => [0, 0, 0],
            range: (0, Math.PI / 2),
            1e-8);

        Assert.Equal(Math.Sin(0.4), path.At(0.4)[0], 1e-8);
        Assert.Equal(Math.Log(2), path.At(0.4)[2], 1e-8);
    }

    [Theory]
    [InlineData(100, 1000)]
    [InlineData(1e4, 100)]
    [InlineData(1e4, 300)]
    [InlineData(1e4, 1000)]
    public void SolveBoundaryValues_WhenHeatRadiatesAway_FindsTheTemperature(double heat, double guess)
    {
        // heat = -50 * T' passes through a wall, and radiates into a room of 300 K
        const double sigma = 5.67e-8;
        var wall = DifferentialEquation.SolveBoundaryValues(
            (x, y) => [-y[1] / 50, 0],
            (inside, outside) =>
                [inside[1] - heat, outside[1] - sigma * (Math.Pow(outside[0], 4) - Math.Pow(300, 4))],
            x => [guess, 0],
            range: (0, 1),
            1e-8);

        var outsideTemperature = Math.Pow(heat / sigma + Math.Pow(300, 4), 0.25);
        Assert.Equal(outsideTemperature, wall.At(1)[0], 1e-4);
        Assert.Equal(outsideTemperature + heat / 50, wall.At(0)[0], 1e-4);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveBoundaryValues_WhenAConditionIsFlatAtTheGuess_StillFindsTheAnswer(double unit)
    {
        // the derivative of y^3 is 0 at 0, but y^3 = 8 has one solution. The line goes from there to 3
        var line = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], 0],
            (start, end) => [Math.Pow(start[0] / unit, 3) - 8, end[0] - 3 * unit],
            t => [0, 0],
            range: (0, 1),
            1e-8 * unit);

        Assert.Equal(2, line.At(0)[0] / unit, 1e-8);
        Assert.Equal(2.5, line.At(0.5)[0] / unit, 1e-8);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void SolveBoundaryValues_WhenTheConditionsDoNotDecideY_Throws(double unit)
    {
        // y'' = 0, so y' is the same at both ends, and y(1) = y(0) + y'
        AssertThrows((start, end) => [start[1] - unit, end[1] - unit]);
        AssertThrows((start, end) => [start[1] - unit, end[1] - 2 * unit]);
        AssertThrows((start, end) => [start[1] - unit, end[0] - start[0] - unit]);
        AssertThrows((start, end) => [start[0] - unit, 0]);

        // one is the other times a constant, on a line and on a curve
        AssertThrows((start, end) => [start[0] + end[1] - unit, 0.3e-9 * (start[0] + end[1] - unit)]);
        AssertThrows((start, end) => [0.1 * start[0] + 0.7 * end[0] - unit, 0.3 * start[0] + 2.1 * end[0] - 3 * unit]);
        AssertThrows((start, end) => [Bend(start[0]), 1.7e5 * Bend(start[0])]);

        // y(0) cancels, and leaves only rounding
        AssertThrows((start, end) => [start[1] - unit, 0.1 * start[0] + 0.2 * start[0] - 0.3 * start[0] + end[1]]);
        AssertThrows((start, end) => [start[1] - unit, start[0] + end[1] - start[0] - unit]);

        // the same beside a large constant, whose rounding is far above the change of a short move
        foreach (var c in new[] { 2e10 * unit, 5e10 * unit, 2e11 * unit, 5e11 * unit })
            AssertThrows((start, end) =>
            [
                start[1] - unit,
                0.1 * (c + start[0]) + 0.2 * (c + start[0]) - 0.3 * (c + start[0]) + end[1] - unit
            ]);

        double Bend(double y) => y / unit + Math.Pow(y / unit, 3) - 10;

        void AssertThrows(Func<Vector<double>, Vector<double>, Vector<double>> conditions)
        {
            foreach (var guess in new[] { 0, unit, 1000 * unit })
            {
                var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveBoundaryValues(
                    (t, y) => [y[1], 0], conditions, t => [guess, 0], (0, 1), 1e-8 * unit));
                Assert.Contains("The conditions do not decide y", error.Message);
            }
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenALogStartsAtItsLimit_FindsTheLine()
    {
        // log(y(0)) = log(3), and the line goes on to 4. At the guess of 0, a short move of y changes the log by 20
        var line = DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], 0],
            (start, end) => [Math.Log(Math.Max(1e-20, start[0])) - Math.Log(3), end[0] - 4],
            t => [0, 0],
            range: (0, 1),
            1e-8);

        Assert.Equal(3, line.At(0)[0], 1e-7);
        Assert.Equal(3.5, line.At(0.5)[0], 1e-7);
    }

    [Theory]
    [InlineData(273.15, 20)]
    [InlineData(101_325, 20)]
    [InlineData(6_371_000, 100)]
    [InlineData(2_460_000.5, 0.5)]
    [InlineData(1.7e9, 10)]
    public void SolveBoundaryValues_WhenALargeConstantCancels_OnlyAnswersIfTheConditionsDecideY(
        double constant, double size)
    {
        // y'' = 0 with y(0) - y'(0) / 3 = size, and the second condition asks for the same if other is 1. Else
        // y(0) = 0 and y'(0) = -3 * size
        foreach (var guess in new[] { 0, 0.05 * size, 0.3 * size, 0.85 * size, 1.7 * size })
        {
            Trajectory<Vector<double>> Solve(double other) => DifferentialEquation.SolveBoundaryValues(
                (t, y) => [y[1], 0],
                (start, end) =>
                [
                    start[0] - start[1] / 3 - size,
                    0.7 * (other * start[0] - start[1] / 3 + constant - (size + constant))
                ],
                t => [guess, 0],
                range: (0, 1),
                1e-6);

            var error = Assert.Throws<CalculationException>(() => Solve(1));
            Assert.Contains("The conditions do not decide y", error.Message);
            var line = Solve(1.5);
            Assert.Equal(0, line.At(0)[0], 1e-5);
            Assert.Equal(-3 * size, line.At(1)[0], 1e-5 * Math.Max(1, size));
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenSlopeJumps_ShortensTheIntervalsThere()
    {
        // a load of 1 beyond 0.3 only: y = max(t - 0.3, 0)^2 / 2 - 0.245 * t
        var path = Solve((t, y) => [y[1], t > 0.3 ? 1 : 0], (0, 1), start: 0, end: 0);

        Assert.Equal(-0.245 * 0.3, path.At(0.3)[0], 1e-8);
        Assert.Equal(0.02 - 0.245 * 0.5, path.At(0.5)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenTheRangeRunsBackwards_GivesTheSameAnswer()
    {
        var path = Solve((t, y) => [y[1], -y[0]], (Math.PI / 2, 0), start: 1, end: 0);

        Assert.Equal(Math.PI / 2, path.Times[0]);
        Assert.Equal(Math.Sin(0.4), path.At(0.4)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenTheAnswerIsKnown_IsWithinTheTolerance()
    {
        // choose y, a wave with a bump, and then the g that makes y'' = p * y' + q * y + g true for it
        var random = new Random(1);
        for (var repeat = 0; repeat < 15; repeat++)
        {
            var (p, q) = (200 * random.NextDouble() - 100, 1000 * random.NextDouble());
            var (rate, center, width) = (20 * random.NextDouble(), random.NextDouble(), 0.03 + random.NextDouble());
            var tolerance = Math.Pow(10, -3 - 6 * random.NextDouble());

            double Bump(double t) => Math.Exp(-(t - center) * (t - center) / width / width);
            double Y(double t) => Math.Sin(rate * t) + Bump(t);
            double Slope(double t) => rate * Math.Cos(rate * t) - 2 * (t - center) / width / width * Bump(t);
            double SecondDerivative(double t) =>
                -rate * rate * Math.Sin(rate * t)
                + (4 * (t - center) * (t - center) / width / width - 2) / width / width * Bump(t);
            double G(double t) => SecondDerivative(t) - p * Slope(t) - q * Y(t);

            var path = Solve((t, y) => [y[1], p * y[1] + q * y[0] + G(t)], (0, 1), Y(0), Y(1), tolerance: tolerance);

            var largest = Enumerable.Range(0, 101).Max(i => Math.Abs(Y(i / 100.0)));
            for (var i = 0; i < 100; i++)
            {
                var t = random.NextDouble();
                Assert.Equal(Y(t), path.At(t)[0], tolerance * Math.Max(1, largest));
            }
        }
    }

    [Fact]
    public void SolveBoundaryValues_WhenFunctionsReuseTheirVectors_GivesTheSamePath()
    {
        Vector<double> slopes = [0, 0];
        Vector<double> misses = [0, 0];
        Vector<double> guess = [0, 0];

        var path = DifferentialEquation.SolveBoundaryValues(
            (t, y) =>
            {
                (slopes[0], slopes[1]) = (y[1], -y[0]);
                y[0] = double.NaN;
                return slopes;
            },
            (start, end) =>
            {
                (misses[0], misses[1]) = (start[0], end[0] - 1);
                start[0] = double.NaN;
                return misses;
            },
            t =>
            {
                guess[0] = t;
                return guess;
            },
            range: (0, Math.PI / 2),
            1e-8);
        path.Values[0][1] = 5;

        Assert.Equal(Math.Sin(0.001), path.At(0.001)[0], 1e-8);
    }

    [Fact]
    public void SolveBoundaryValues_WhenItCannotGoOn_SaysWhy()
    {
        AssertSays("slope has no value at t = 0", () => Solve((t, y) => [y[1], -2 / t * y[1]], (0, 1), 1, 0));
        AssertSays("as if one of them repeats another", () => DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], -y[0]], (start, end) => [start[0], 2 * start[0] - 1], t => [0, 0], (0, 1), 1e-8));
        AssertSays("conditions have no value for the guess", () => DifferentialEquation.SolveBoundaryValues(
            (t, y) => [y[1], 0], (start, end) => [Math.Log(start[0]), end[0]], t => [0, 0], (0, 1), 1e-8));
        AssertSays("conditions have no value if y moves a little", () => DifferentialEquation.SolveBoundaryValues(
            (t, y) => [0], (start, end) => [Math.Sqrt(-start[0]) - 2], t => [0], (0, 1), 1e-8));
        AssertSays("Rounding", () => Solve((t, y) => [y[1], -y[0]], (0, 1), 0, 1, tolerance: 1e-17));

        // y'' = 1 / |t - 1/3| has no finite slope at 1/3
        AssertSays("too short at t = 0.333", () => Solve((t, y) => [y[1], 1 / Math.Abs(t - 1 / 3.0)], (0, 1), 0, 0));

        static void AssertSays(string expected, Action solve) =>
            Assert.Contains(expected, Assert.Throws<CalculationException>(solve).Message);
    }

    [Fact]
    public void SolveBoundaryValues_WhenAnArgumentIsWrong_Throws()
    {
        AssertThrows("conditions", conditions: (start, end) => [start[0]]);
        AssertThrows("guess", guess: t => t < 0.5 ? [0, 0] : [0]);
        AssertThrows("guess", guess: t => [t, 1 / t]);
        AssertThrows("slope", slope: (t, y) => [y[1]]);
        AssertThrows("range", range: (1, 1));
        AssertThrows("range", range: (0, double.PositiveInfinity));
        AssertThrows("tolerance", tolerance: 0);

        static void AssertThrows(
            string name,
            Func<double, Vector<double>, Vector<double>>? slope = null,
            Func<Vector<double>, Vector<double>, Vector<double>>? conditions = null,
            Func<double, Vector<double>>? guess = null,
            (double, double)? range = null,
            double tolerance = 1e-8)
        {
            var error = Assert.ThrowsAny<ArgumentException>(() => DifferentialEquation.SolveBoundaryValues(
                slope ?? ((t, y) => [y[1], -y[0]]),
                conditions ?? ((start, end) => [start[0], end[0] - 1]),
                guess ?? (t => [0, 0]),
                range ?? (0, 1),
                tolerance));
            Assert.Equal(name, error.ParamName);
        }
    }

    /// <summary>Two values, where the first one is known at both ends.</summary>
    private static Trajectory<Vector<double>> Solve(
        Func<double, Vector<double>, Vector<double>> slope,
        (double From, double To) range,
        double start,
        double end,
        Func<double, Vector<double>>? guess = null,
        double tolerance = 1e-8)
    {
        return DifferentialEquation.SolveBoundaryValues(
            slope, (first, last) => [first[0] - start, last[0] - end], guess ?? (t => [0, 0]), range, tolerance);
    }
}
