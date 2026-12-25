using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Tests.Optimization.TestObjectives;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>LimitedMemoryBfgs with a lowest and a highest value for each input.</summary>
public class LimitsTests
{
    private const double Infinity = double.PositiveInfinity;

    private static readonly LimitedMemoryBfgs<double> Optimizer = new(1e-8, 1000);

    [Fact]
    public void Minimize_WhenTheMinimumIsBeyondALimit_EndsExactlyOnIt()
    {
        // f = ((x + 1)^2 + (y - 1)^2) / 2 is lowest at (-1, 1). With x at least 0, that is (0, 1)
        // the gradient there is (1, 0): for each 1 that the limit moves up, f goes up by about 1
        var result = Optimizer.Minimize(
            p => new Evaluation<double>(
                (Square(p[0] + 1) + Square(p[1] - 1)) / 2, Vector<double>.From([p[0] + 1, p[1] - 1])),
            initial: Vector<double>.From([1, 2]),
            lower: Vector<double>.From([0, -Infinity]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Position[0]);
        Assert.Equal(1, result.Position[1], 1e-8);
        Assert.Equal(1, result.Gradient![0]);
    }

    [Fact]
    public void Minimize_WhenThereIsOnlyAnUpperLimit_LeavesTheOtherSideFree()
    {
        // f = ((x + 3)^2 + (y - 3)^2) / 2 is lowest at (-3, 3). With neither above 0, that is (-3, 0)
        var result = Optimizer.Minimize(
            p => new Evaluation<double>(
                (Square(p[0] + 3) + Square(p[1] - 3)) / 2, Vector<double>.From([p[0] + 3, p[1] - 3])),
            initial: Vector<double>.From([-1, -1]),
            upper: Vector<double>.From([0, 0]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(-3, result.Position[0], 1e-8);
        Assert.Equal(0, result.Position[1]);
    }

    [Fact]
    public void Minimize_WhenTheMinimumIsInACorner_EndsExactlyInIt()
    {
        // problem 45 of Hock and Schittkowski: 2 - a * b * c * d * e / 120, where the limits are 1, 2, 3, 4 and 5
        // a larger input always helps, so the answer is 2 - 120 / 120 = 1
        var result = Optimizer.Minimize(
            p => Gradient.At(x => 2 - x[0] * x[1] * x[2] * x[3] * x[4] / 120, p),
            initial: Vector<double>.From([0.5, 0.5, 0.5, 0.5, 0.5]),
            lower: new Vector<double>(5),
            upper: Vector<double>.From([1, 2, 3, 4, 5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal([1, 2, 3, 4, 5], result.Position.AsSpan().ToArray());
        Assert.Equal(1, result.Value, 1e-15);
    }

    [Fact]
    public void Minimize_WhenALimitCutsTheRosenbrockValley_FindsTheLowestPointOnIt()
    {
        // problem 2 of Hock and Schittkowski: y has to be at least 1.5, and the minimum is at (1, 1)
        // on y = 1.5 the derivative by x is 400 * x^3 - 598 * x - 2. It is 0 at x = 2 * a * cos(acos(1 / b) / 3),
        // where a = root(598 / 1200) and b = 400 * a^3. From x = -2 the search finds another minimum, at x = -1.22
        var a = Math.Sqrt(598.0 / 1200);
        var b = 400 * a * a * a;

        var result = Optimizer.Minimize(
            Rosenbrock,
            initial: Vector<double>.From([2, 2]),
            lower: Vector<double>.From([-Infinity, 1.5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(2 * a * Math.Cos(Math.Acos(1 / b) / 3), result.Position[0], 1e-9);
        Assert.Equal(1.5, result.Position[1]);
    }

    [Fact]
    public void Minimize_WhenTheLimitsAreNeverMet_TakesTheSameSteps()
    {
        var initial = Vector<double>.From([-1.2, 1]);

        var free = Optimizer.Minimize(Rosenbrock, initial);
        var limited = Optimizer.Minimize(
            Rosenbrock, initial, Vector<double>.From([-5, -5]), Vector<double>.From([5, Infinity]));

        Assert.Equal(free.Position.AsSpan().ToArray(), limited.Position.AsSpan().ToArray());
        Assert.Equal(free.Iterations, limited.Iterations);
    }

    [Fact]
    public void Minimize_WhenGivenRandomQuadratics_MeetsTheConditionsForAMinimum()
    {
        // on a convex quadratic, a point is the minimum if the gradient is 0 for every input between its limits, not
        // negative on a lower limit, and not positive on an upper one (the Karush-Kuhn-Tucker conditions)
        var random = new Random(1);
        double Uniform(double from, double to) => from + (to - from) * random.NextDouble();

        for (var problem = 0; problem < 100; problem++)
        {
            var n = random.Next(1, 30);
            var a = Matrix<double>.Create(n + 5, n, (_, _) => Uniform(-1, 1));
            var b = Vector<double>.Create(n + 5, _ => Uniform(-3, 3));
            var lower = Vector<double>.Create(n, _ => random.Next(4) == 0 ? -Infinity : Uniform(-1, 0));
            var upper = Vector<double>.Create(n, _ => random.Next(4) == 0 ? Infinity : Uniform(0, 1));

            // f = |A * x - b|^2 / 2
            var result = new LimitedMemoryBfgs<double>(1e-6, 2000).Minimize(p =>
            {
                for (var i = 0; i < n; i++)
                {
                    Assert.True(lower[i] <= p[i] && p[i] <= upper[i], "Asked for a value outside the limits");
                }

                var residual = a * p - b;
                return new Evaluation<double>(residual.SquaredNorm / 2, a.Transpose() * residual);
            }, new Vector<double>(n), lower, upper);

            Assert.Equal(TerminationReason.Converged, result.Reason);
            for (var i = 0; i < n; i++)
            {
                if (result.Position[i] > lower[i]) Assert.True(result.Gradient![i] <= 1e-6);
                if (result.Position[i] < upper[i]) Assert.True(result.Gradient![i] >= -1e-6);
            }
        }
    }

    [Fact]
    public void Minimize_WhenThereIsNoValueOnTheLimit_StaysInside()
    {
        // f = x - log(x) is lowest at 1 and infinite at 0. The second step from 4 goes far below 0, so it is cut to 0
        var positions = new List<double>();

        var result = Optimizer.Minimize(p =>
        {
            positions.Add(p[0]);
            return Gradient.At(x => x[0] - Dual.Log(x[0]), p);
        }, Vector<double>.From([4]), lower: Vector<double>.From([0]));

        Assert.Equal(0, positions.Min());
        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Position[0], 1e-8);
    }

    [Fact]
    public void Minimize_WhenTheLimitsLeaveAStepThatGoesUphill_DoesNotTryIt()
    {
        // f = 2 * x^2 + 3 * x + y^2 / 2 + 9 * y with y at least -1 is lowest at (-3/4, -1). The first step from (0, 0)
        // goes along -(3, 9) and has a length of 1. The next one raises x to win more by lowering y, but y has only
        // 0.05 left. So the whole step would go uphill, and end at an x above 0
        var positions = new List<double>();

        var result = Optimizer.Minimize(
            p =>
            {
                positions.Add(p[0]);
                return Gradient.At(v => 2 * v[0] * v[0] + 3 * v[0] + v[1] * v[1] / 2 + 9 * v[1], p);
            },
            initial: new Vector<double>(2),
            lower: Vector<double>.From([-2, -1]),
            upper: Vector<double>.From([1, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(-0.75, result.Position[0], 1e-8);
        Assert.Equal(0, positions.Max());
    }

    [Theory]
    [InlineData(1000, 1, 0, 0)]
    [InlineData(1000, 2, 0, 0)]
    [InlineData(100, 10, 0, -0.5)]
    public void Minimize_WhenALimitCutsAStepAndTheRestGoesUphill_GoesOnDownhill(
        double steepness, double slope, double x, double y)
    {
        // f = steepness * (x - slope * y)^2 + (y - 2)^2 is a steep valley that falls towards y = 2. With y at most 1
        // the lowest point is (slope, 1), and f is 1. The search comes within 1e-15 of y = 1, and off the valley
        var result = Optimizer.Minimize(
            p => ValleyAt(p, steepness, slope), initial: [x, y], upper: [Infinity, 1]);

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(slope, result.Position[0], 1e-8);
        Assert.Equal(1, result.Position[1]);
        Assert.Equal(1, result.Value, 1e-12);
    }

    [Fact]
    public void Minimize_WhenALimitCutsAStepAndNothingGoesDownhill_Stops()
    {
        // f = |x| + y^2, but the gradient of |x| is given as 1 on both sides. So below 0 each step still aims at the
        // limit of x = -0.5, and at a small y that costs more than y can gain. Forgetting the steps does not help
        var calls = 0;
        var result = Optimizer.Minimize(p =>
        {
            Assert.True(calls++ < 5000, "It goes on without end");
            return new Evaluation<double>(Math.Abs(p[0]) + Square(p[1]), Vector<double>.From([1, 2 * p[1]]));
        }, initial: [2, 1], lower: [-0.5, -Infinity]);

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.InRange(result.Position[0], -0.5, 0);
        Assert.InRange(result.Position[1], -0.5, 0.5);
    }

    private static Evaluation<double> ValleyAt(Vector<double> p, double steepness, double slope)
    {
        var off = p[0] - slope * p[1];

        return new Evaluation<double>(
            steepness * off * off + Square(p[1] - 2),
            Vector<double>.From([2 * steepness * off, -2 * steepness * slope * off + 2 * (p[1] - 2)]));
    }

    [Fact]
    public void Minimize_WhenAStepOnlyMovedAnInputThatIsNowHeld_ForgetsIt()
    {
        // f = x^2 + x * y + y^2, so g = (2x + y, x + 2y). From (1, -1/2) that is (3/2, 0), so the first step moves x
        // alone, onto its limit of 1/2. Without x, nothing is left of that step, and there is no s . y to divide by
        var result = Optimizer.Minimize(
            p => Gradient.At(v => v[0] * v[0] + v[0] * v[1] + v[1] * v[1], p),
            initial: Vector<double>.From([1, -0.5]),
            lower: Vector<double>.From([0.5, -5]),
            upper: Vector<double>.From([5, 5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0.5, result.Position[0]);
        Assert.Equal(-0.25, result.Position[1], 1e-8);
    }

    [Fact]
    public void Minimize_WhenNoStepIsLeftAndTheObjectiveIsSteep_MovesAtMostOne()
    {
        // the same f times 1e17. Once the first step is forgotten no curvature is known, and a step as long as the
        // gradient could not be halved often enough
        var result = new LimitedMemoryBfgs<double>(tolerance: 1e9, maxIterations: 1000).Minimize(
            p => Gradient.At(v => 1e17 * (v[0] * v[0] + v[0] * v[1] + v[1] * v[1]), p),
            initial: Vector<double>.From([1, -0.5]),
            lower: Vector<double>.From([0.5, -5]),
            upper: Vector<double>.From([5, 5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0.5, result.Position[0]);
        Assert.Equal(-0.25, result.Position[1], 1e-7);
    }

    [Fact]
    public void Minimize_WhenALimitCutsTheStep_AsksForTheDecreaseOfWhatIsLeft()
    {
        // f = x with x at least 0. The first whole step from 1e-5 has a length of 1, and the limit leaves 1e-5 of it
        // the decrease is all that so short a step can give, so it is enough
        var evaluations = 0;

        var result = Optimizer.Minimize(
            p =>
            {
                evaluations++;
                return Gradient.At(v => v[0], p);
            },
            initial: Vector<double>.From([1e-5]),
            lower: Vector<double>.From([0]),
            upper: Vector<double>.From([1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Position[0]);
        Assert.Equal(3, evaluations);
    }

    [Fact]
    public void Minimize_WhenItStartsInTheWrongCorner_LeavesIt()
    {
        // lowest at (0, 1). With x = (sin(t) + 1) / 2 in place of limits, the slope by t is 0 at both ends, so a
        // search would never leave (1, 0)
        var result = Optimizer.Minimize(
            p => new Evaluation<double>(p[0] - p[1], Vector<double>.From([1, -1])),
            initial: Vector<double>.From([1, 0]),
            lower: Vector<double>.From([0, 0]),
            upper: Vector<double>.From([1, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal([0, 1], result.Position.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenTwoLimitsAreEqual_HoldsThatInput()
    {
        // with x = 0.5, (1 - x)^2 cannot change, and 100 * (y - x^2)^2 is lowest at y = 0.25
        var result = Optimizer.Minimize(
            Rosenbrock,
            initial: Vector<double>.From([0.5, 3]),
            lower: Vector<double>.From([0.5, -Infinity]),
            upper: Vector<double>.From([0.5, Infinity]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0.5, result.Position[0]);
        Assert.Equal(0.25, result.Position[1], 1e-9);
    }

    [Fact]
    public void Minimize_WhenGivenSinglePrecisionObjective_EndsExactlyOnTheLimit()
    {
        // 0.1f has no exact value, so this would miss it if the step were only made shorter
        var result = new LimitedMemoryBfgs<float>(1e-5f, 100).Minimize(
            p => new Evaluation<float>(p.SquaredNorm, 2f * p),
            Vector<float>.From([2, -1]),
            Vector<float>.From([0.1f, -5]),
            Vector<float>.From([5, 5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0.1f, result.Position[0]);
        Assert.Equal(0, result.Position[1], 1e-5f);
    }

    [Fact]
    public void Minimize_WhenTheObjectiveChangesTheLimits_KeepsTheOnesItWasGiven()
    {
        var lower = Vector<double>.From([1]);

        var result = Optimizer.Minimize(p =>
        {
            lower[0] = -100;
            return new Evaluation<double>(p[0] * p[0], 2.0 * p);
        }, Vector<double>.From([3]), lower, Vector<double>.From([5]));

        Assert.Equal(1, result.Position[0]);
    }

    [Theory]
    [InlineData(0, 2, 1, "lower")]
    [InlineData(0, double.NaN, 1, "lower")]
    [InlineData(0, -1, double.NaN, "lower")]
    [InlineData(-2, -1, 1, "initial")]
    [InlineData(2, -1, 1, "initial")]
    [InlineData(double.NaN, -1, 1, "initial")]
    public void Minimize_WhenGivenBadLimits_NamesTheInput(double initial, double lower, double upper, string name)
    {
        var error = Assert.Throws<ArgumentException>(name, () => Optimizer.Minimize(
            Rosenbrock,
            Vector<double>.From([0, initial]),
            Vector<double>.From([-1, lower]),
            Vector<double>.From([1, upper])));

        Assert.StartsWith($"{name}[1] is ", error.Message);
    }

    [Fact]
    public void Minimize_WhenThereAreTooFewLimits_Throws()
    {
        var (one, two) = (new Vector<double>(1), new Vector<double>(2));

        Assert.Throws<ArgumentException>("lower", () => Optimizer.Minimize(Rosenbrock, two, one, two));
        Assert.Throws<ArgumentException>("upper", () => Optimizer.Minimize(Rosenbrock, two, two, one));
    }

    [Fact]
    public void Minimize_WhenLimitsAreEmptyByAccident_DoesNotTakeThemAsLeftOut()
    {
        // an array for limits that nobody found, and lists that were left out on purpose
        double[] found = [.. new[] { 1.0, 2 }.Where(limit => limit > 5)];
        double[]? none = null;
        double[] start = [2, 2];

        var lower = Assert.Throws<ArgumentException>("lower", () => Optimizer.Minimize(Rosenbrock, start, found));
        var upper = Assert.Throws<ArgumentException>("upper", () => Optimizer.Minimize(Rosenbrock, start, [], found));
        var vector = Assert.Throws<ArgumentException>(
            "lower", () => Optimizer.Minimize(Rosenbrock, start, new Vector<double>(0)));
        var linear = Assert.Throws<ArgumentException>("upper", () => LinearProgram.Minimize([1, 1], [], [0, 0], found));

        Assert.All(new[] { lower, upper, vector, linear }, error =>
            Assert.Contains("Expected 2 limits, but got 0", error.Message));

        var free = Optimizer.Minimize(Rosenbrock, start).Position.ToArray();
        Assert.Equal(free, Optimizer.Minimize(Rosenbrock, start, [], []).Position.ToArray());
        Assert.Equal(free, Optimizer.Minimize(Rosenbrock, start, none, none).Position.ToArray());
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValues_EstimatesTheGradientOnTheLimit()
    {
        // x^2 + (y - 1)^2 with x at least 3 is lowest at (3, 1), where the gradient is (6, 0). The estimate for x looks
        // to one side: ((3 + h)^2 - 9) / h = 6 + h, with an h of 3 * 6e-6
        var result = Optimizer.Minimize(
            p => Square(p[0]) + Square(p[1] - 1),
            initial: Vector<double>.From([4, 0]),
            lower: Vector<double>.From([3, -Infinity]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(3, result.Position[0]);
        Assert.Equal(1, result.Position[1], 1e-8);
        Assert.Equal(6, result.Gradient![0], 2e-5);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesInACurvedValley_FindsTheAnswerOnTheEdge()
    {
        // the valley of Rosenbrock with y at least 1.5. On that edge the slope by x is 400 * x^3 - 598 * x - 2, and its
        // largest root is 1.2243707487 (from numpy.roots)
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Rosenbrock(p).Value,
            initial: Vector<double>.From([2, 2]),
            lower: Vector<double>.From([-Infinity, 1.5]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1.2243707487, result.Position[0], 1e-7);
        Assert.Equal(1.5, result.Position[1]);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesThatEndAtTheLimits_NeverAsksOutside()
    {
        // 4 * x - 7 * log(x) is lowest at 7/4, and root(y) + root(1 - z) at y = 0 and z = 1. Outside there is no value
        var positions = new List<Vector<double>>();

        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p =>
            {
                positions.Add(p);
                return 4 * p[0] - 7 * Math.Log(p[0]) + Math.Sqrt(p[1]) + Math.Sqrt(1 - p[2]);
            },
            initial: Vector<double>.From([1, 0.5, 0.5]),
            lower: new Vector<double>(3),
            upper: Vector<double>.From([Infinity, 1, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1.75, result.Position[0], 1e-6);
        Assert.Equal([0, 1], result.Position[1..].AsSpan().ToArray());
        Assert.All(positions, p => Assert.True(p[0] >= 0 && p[1] is >= 0 and <= 1 && p[2] is >= 0 and <= 1));
    }

    [Theory]
    [InlineData(1, 2)] // rounded to cents, so the values close by are all equal
    [InlineData(1e-6, 15)] // so small that the gradient is within the tolerance far from the answer
    public void Minimize_WhenTheEstimateSeesNoSlopeButThereIsOne_DoesNotSayConverged(double unit, int digits)
    {
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Math.Round(unit * Square(p[0] - 3), digits), new Vector<double>(1), new Vector<double>(1));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesAndTwoEqualLimits_HoldsThatInput()
    {
        // with x = 0.5 the lowest y is 0.25, as above. This objective also changes the vector it is given
        var result = new LimitedMemoryBfgs<double>(1e-6, 1000).Minimize(
            p =>
            {
                var value = Rosenbrock(p).Value;
                p[0] = p[1] = 100;
                return value;
            },
            initial: Vector<double>.From([0.5, 3]),
            lower: Vector<double>.From([0.5, -Infinity]),
            upper: Vector<double>.From([0.5, Infinity]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0.5, result.Position[0]);
        Assert.Equal(0.25, result.Position[1], 1e-7);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesInSinglePrecision_FindsTheMinimum()
    {
        var result = new LimitedMemoryBfgs<float>(1e-3f, 100).Minimize(
            p => (p[0] - 3) * (p[0] - 3) + 10 * (p[1] + 1) * (p[1] + 1), new Vector<float>(2), new Vector<float>(2));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(3, result.Position[0], 1e-2f);
        Assert.Equal(0, result.Position[1]);
    }

    [Theory]
    [InlineData(1e-8, 1e-8)] // the limits are close together
    [InlineData(1e12, 1e6)] // doubles are 0.0001 apart there
    public void Minimize_WhenInputsAreVerySmallOrLarge_FitsTheStepsToThem(double size, double width)
    {
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Square((p[0] - 3 * size) / width),
            initial: Vector<double>.From([size]),
            lower: new Vector<double>(1),
            upper: Vector<double>.From([10 * size]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(3, result.Position[0] / size, 1e-4);
    }

    [Theory]
    [InlineData(1, 1e-16)] // the upper limit is the next double, 2.2e-16 above 1
    [InlineData(1, 1e-14)]
    [InlineData(1, 1e-13)]
    [InlineData(1, 1e-11)]
    [InlineData(-3, 1e-14)]
    [InlineData(1e-6, 1e-14)]
    [InlineData(1.7e9, 1e-14)] // seconds since 1970, and limits 17 microseconds apart
    public void Minimize_WhenTheLimitsAreAFewDoublesApart_FindsTheLowerOne(double lower, double share)
    {
        // x - lower rises and lower - x falls, so each is lowest on a limit. Start from both and from the middle
        var upper = Math.Max(lower + share * Math.Abs(lower), Math.BitIncrement(lower));

        foreach (var start in new[] { lower, lower + (upper - lower) / 2, upper })
        {
            AssertEndsAt(lower, p => p[0] - lower, start);
            AssertEndsAt(upper, p => lower - p[0], start);
        }

        void AssertEndsAt(double expected, Func<Vector<double>, double> objective, double start)
        {
            var result = new LimitedMemoryBfgs<double>(1e-6, 100).Minimize(objective, [start], [lower], [upper]);

            Assert.Equal(TerminationReason.Converged, result.Reason);
            Assert.Equal(expected, result.Position[0]);
        }
    }

    [Theory]
    [InlineData(-3)]
    [InlineData(3)]
    public void Minimize_WhenRoundedCostIsLowerToOneSide_DoesNotSayConverged(double lowest)
    {
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Math.Round(Square(p[0] - lowest), 2), new Vector<double>(1));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
    }

    [Theory]
    [InlineData(2)] // from 2 to 2.005 the cost falls from 20 to 19.8, and both are 20 in whole euros
    [InlineData(1.988)] // the cost is 20 there and uphill of it 21, but downhill it is still 20
    public void Minimize_WhenRoundingHidesThatOneSideIsLower_DoesNotSayConverged(double start)
    {
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Math.Round(20 * Square(p[0] - 3)), Vector<double>.From([start]));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
    }

    [Fact]
    public void Minimize_WhenTheSearchEndsJustInsideALimit_StillSaysConverged()
    {
        // x^2 is lowest on the limit at 0. The search ends at about 1e-9, and the limit is lower by only 1e-18
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => Square(p[0]), Vector<double>.From([3]), lower: new Vector<double>(1));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Position[0], 1e-5);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(Infinity)]
    public void Minimize_WhenThereIsNoValueJustBesideTheMinimum_StillSaysConverged(double outside)
    {
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => p[0] > 3.001 ? outside : Square(p[0] - 3), new Vector<double>(1));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(3, result.Position[0], 1e-5);
    }

    [Fact]
    public void Minimize_WhenAnInputChangesNothing_DoesNotSayConverged()
    {
        // any second input is as good, and the values cannot tell that from an objective that is rounded
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(p => Square(p[0] - 3), new Vector<double>(2));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(3, result.Position[0], 1e-5);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 2)]
    [InlineData(-3, 3)]
    public void Minimize_WhenGivenOnlyValuesThatFallWithoutEnd_DoesNotSayConverged(double x, double y)
    {
        // along x = y this is 2 * x, which has no lowest value. Far out the square hides that slope from the estimate,
        // and at -1e21 the gradient came out as 0
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000)
            .Minimize(p => p[0] + p[1] + 5 * (p[0] - p[1]) * (p[0] - p[1]), [x, y]);

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.True(result.Value < -1e10);

        // a third input that two equal limits hold at 0 hides no slope, but the other two still do
        var held = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => p[0] + p[1] + 5 * (p[0] - p[1]) * (p[0] - p[1]) + p[2],
            [x, y, 0],
            lower: [-Infinity, -Infinity, 0],
            upper: [Infinity, Infinity, 0]);

        Assert.Equal(TerminationReason.NoFurtherProgress, held.Reason);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesAndTheMinimumIsFarOut_StillSaysConverged()
    {
        // for x = y this is 2e8 * x + 1e-4 * x^2, which is lowest at -1e12, with the value -1e20
        var result = new LimitedMemoryBfgs<double>(1e-5, 1000).Minimize(
            p => 1e8 * (p[0] + p[1]) + 5e-5 * p.SquaredNorm + 1e-3 * (p[0] - p[1]) * (p[0] - p[1]), [1, 1]);

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(-1e12, result.Position[0], 1e3);
        Assert.Equal(-1e20, result.Value, 1e5);
    }

    [Fact]
    public void Minimize_WhenGivenOnlyValuesOfASteepSlope_StillSaysConvergedOnTheLimit()
    {
        // x is held at 0, where the slope of 10,000 is a rise to one side only and hides nothing
        var result = new LimitedMemoryBfgs<double>(1e-12, 1000).Minimize(p => 1e4 * p[0], [1], lower: [0]);

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Position[0]);
    }

    [Fact]
    public void Minimize_WhenGivenNoFunctionOfValues_Throws()
    {
        Func<Vector<double>, double> none = null!;

        Assert.Throws<ArgumentNullException>("objective", () => Optimizer.Minimize(none, new Vector<double>(1)));
    }

    private static double Square(double x) => x * x;
}
