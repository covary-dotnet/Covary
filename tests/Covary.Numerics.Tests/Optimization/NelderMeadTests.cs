using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Tests.LinearAlgebra;

namespace Covary.Numerics.Tests.Optimization;

public class NelderMeadTests
{
    [Fact]
    public void Minimize_WhenGivenAOneDimensionalBowl_ExpandsAndContractsAsWorkedByHand()
    {
        // f = (x - 3)^2 with corners 0 and 1. The worst is 0, so each point is 1 + length * (1 - 0)
        // reflected 2 is better than 1, so try the expanded 3, which is better still. The corners are now 3 and 1
        // reflected 5 is no better than 1, so contract inside: 3 - 1/2 * (3 - 1) = 2
        var positions = new List<double>();

        var result = new NelderMead<double>(1, 0.1, 2).Minimize(p =>
        {
            positions.Add(p[0]);
            return (p[0] - 3) * (p[0] - 3);
        }, new Vector<double>(1));

        Assert.Equal([0, 1, 2, 3, 5, 2], positions);
        Assert.Equal(3, result.Position[0]);
        Assert.Equal(0, result.Value);
        Assert.Null(result.Gradient);
        Assert.Equal(2, result.Iterations);
        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
    }

    [Fact]
    public void Minimize_WhenReflectedCornerIsNoBetter_ContractsTheTriangle()
    {
        // f = |x| + |y| with corners (0, 0), (1, 0) and (0, 1). The worst is (0, 1), and the center is (1/2, 0)
        // reflected (1, -1) has 2, and contracted (1/4, 1/2) has 3/4, which is below 1 and takes its place
        // now (1, 0) is the worst, and the center is (1/8, 1/4)
        // reflected (-3/4, 1/2) has 5/4, and contracted (9/16, 1/8) has 11/16
        var positions = new List<(double, double)>();

        new NelderMead<double>(1, 0.1, 2).Minimize(p =>
        {
            positions.Add((p[0], p[1]));
            return Math.Abs(p[0]) + Math.Abs(p[1]);
        }, new Vector<double>(2));

        Assert.Equal(
            [(0, 0), (1, 0), (0, 1), (1, -1), (0.25, 0.5), (-0.75, 0.5), (0.5625, 0.125)], positions);
    }

    [Fact]
    public void Minimize_WhenGivenRosenbrock_FindsMinimum()
    {
        // a long curved valley with its lowest point at (1, 1)
        var result = new NelderMead<double>(0.5, 1e-8, 1000).Minimize(
            p => 100 * Square(p[1] - p[0] * p[0]) + Square(1 - p[0]), Vector<double>.From([-1.2, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        AssertClose([1, 1], result, 1e-6);
    }

    [Fact]
    public void Minimize_WhenNoSimpleFormulaGivesTheMinimum_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, worked out to 30 digits as the point where the gradient is 0
        var result = new NelderMead<double>(1, 1e-9, 1000).Minimize(
            p => p.SquaredNorm + Math.Exp(p[0] + 2 * p[1]), new Vector<double>(2));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        AssertClose([-0.191717271345740582, -0.383434542691481165], result, 1e-7);
        Assert.Equal(0.567212103352762780, result.Value, 1e-14);
    }

    [Fact]
    public void Minimize_WhenGivenRandomBowls_FindsTheirMinimum()
    {
        // f = |A * (x - m)|^2 is lowest at m, and adding I keeps A away from singular
        var random = new Random(1);

        for (var i = 0; i < 100; i++)
        {
            var size = 1 + i % 5;
            var minimum = Vector<double>.Create(size, _ => 4 * random.NextDouble() - 2);
            var a = Matrix<double>.Identity(size)
                    + Vector<double>.Create(size, _ => random.NextDouble())
                        .OuterProduct(Vector<double>.Create(size, _ => random.NextDouble()));

            var result = new NelderMead<double>(1, 1e-7, 5000).Minimize(
                p => (a * (p - minimum)).SquaredNorm, new Vector<double>(size));

            Assert.Equal(TerminationReason.Converged, result.Reason);
            AssertClose(minimum.AsSpan().ToArray(), result, 1e-6);
        }
    }

    [Fact]
    public void Minimize_WhenSimplexCollapsesOnASlope_FindsTheMinimumWithANewOne()
    {
        // McKinnon's function, x^2 * (360 if x < 0, else 6) + y + y^2, is lowest at (0, -1/2). It falls along -y at 0
        // from these corners every step is an inside contraction, so the triangle goes flat and shrinks to (0, 0)
        // the objective is given u and v, where (0, 0), (1, 0) and (0, 1) are the corners of McKinnon's triangle
        var root = Math.Sqrt(33);
        var values = new List<double>();

        double McKinnon(Vector<double> p)
        {
            var x = p[0] + (1 + root) / 8 * p[1];
            var y = p[0] + (1 - root) / 8 * p[1];
            var value = (x < 0 ? 360 : 6) * x * x + y + y * y;
            values.Add(value);
            return value;
        }

        var result = new NelderMead<double>(1, 1e-7, 1000).Minimize(McKinnon, new Vector<double>(2));

        // the first search finds nothing below the 0 where it started, and creeps up to it
        Assert.All(values.Take(100), value => Assert.True(value >= 0));
        Assert.Contains(values.Take(200), value => value is > 0 and < 1e-6);

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(-0.25, result.Value, 1e-10);
    }

    [Fact]
    public void Minimize_WhenObjectiveIsNoisy_ComesAsCloseAsTheNoiseAllows()
    {
        // f = x^2 + y^2 with noise of at most 0.001. The answer is no higher than f(0, 0) can look, which is 0.001
        // so x^2 + y^2 is about 0.002 at most, unless noise misleads the search on the way. Allow five times that
        var random = new Random(1);

        var result = new NelderMead<double>(1, 1e-4, 1000).Minimize(
            p => p.SquaredNorm + 0.001 * (2 * random.NextDouble() - 1), Vector<double>.From([3, -2]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.SquaredNorm < 0.01);
    }

    [Theory]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NaN)]
    public void Minimize_WhenObjectiveHasNoValueBeyondALimit_FollowsTheLimit(double outside)
    {
        // the point of the half plane x + y <= 1 that is closest to (2, 2) is (1/2, 1/2)
        // from (0, -1) the search reaches the limit away from there, and has to move along it
        var result = new NelderMead<double>(0.5, 1e-7, 1000).Minimize(
            p => p[0] + p[1] <= 1 ? Square(p[0] - 2) + Square(p[1] - 2) : outside, Vector<double>.From([0, -1]));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.True(result.Position[0] + result.Position[1] <= 1);
        AssertClose([0.5, 0.5], result, 1e-3);
    }

    [Fact]
    public void Minimize_WhenLimitsAreWrittenWithASine_Converges()
    {
        // (x - 2)^2 + (y - x)^2 for x and y from -1 to 1 is lowest at the corner (1, 1), where its value is 1
        var result = new NelderMead<double>(1, 1e-8, 1000).Minimize(p =>
        {
            var (x, y) = (Math.Sin(p[0]), Math.Sin(p[1]));
            return Square(x - 2) + Square(y - x);
        }, new Vector<double>(2));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Value, 1e-14);
    }

    [Theory]
    [InlineData(0.6, TerminationReason.Converged)] // the check starts from 1 and 0.4
    [InlineData(1.5, TerminationReason.NoFurtherProgress)] // the check starts from 1 and -0.5
    public void Minimize_WhenStartHasNoValue_ConvergesOnlyIfTheCheckMeetsNoLimit(
        double initialStep, TerminationReason reason)
    {
        // x - log(x) is lowest at 1, and has no value at the start, -0.4. The next corner is above 0
        var result = new NelderMead<double>(initialStep, 1e-8, 1000).Minimize(
            p => p[0] - Math.Log(p[0]), Vector<double>.From([-0.4]));

        Assert.Equal(reason, result.Reason);
        AssertClose([1], result, 1e-7);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Minimize_WhenNoCornerIsFinite_ReturnsNumericalFailure(double value)
    {
        var result = new NelderMead<double>(1, 1e-6, 10).Minimize(_ => value, new Vector<double>(2));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenObjectiveFallsWithoutLimit_NeverConverges()
    {
        // each expansion doubles the distance, so -x passes the largest double after about 1000 steps
        TerminationReason ReasonAfter(int maxIterations) =>
            new NelderMead<double>(1, 1e-6, maxIterations).Minimize(p => -p[0], new Vector<double>(1)).Reason;

        Assert.Equal(TerminationReason.MaximumIterations, ReasonAfter(500));
        Assert.Equal(TerminationReason.NumericalFailure, ReasonAfter(5000));
    }

    [Fact]
    public void Minimize_WhenOnlyTwoCornersAreClose_TakesAnotherStep()
    {
        // the first step replaces (0, 1) by (1/4, 1/2), which is 0.56 from the best corner (0, 0). But (1, 0) is still
        // 1 away, so a second step halves the triangle, and the check that follows takes a third
        var heights = new Dictionary<(double, double), double>
        {
            [(0, 0)] = 0,
            [(1, 0)] = 1,
            [(0, 1)] = 2,
            [(0.25, 0.5)] = 0.5
        };

        var result = new NelderMead<double>(1, 0.6, 100).Minimize(
            p => heights.GetValueOrDefault((p[0], p[1]), 9), new Vector<double>(2));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(3, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenObjectiveIsFlat_ShrinksTowardsTheStart()
    {
        // with corners (0, 0), (1, 0) and (0, 1), neither the reflected (1, -1) nor the contracted (1/4, 1/2) is lower
        // so the last two corners move halfway to the first
        var positions = new List<(double, double)>();

        var result = new NelderMead<double>(1, 1e-6, 1000).Minimize(p =>
        {
            positions.Add((p[0], p[1]));
            return 7;
        }, new Vector<double>(2));

        Assert.Equal([(0, 0), (1, 0), (0, 1), (1, -1), (0.25, 0.5), (0.5, 0), (0, 0.5)], positions.Take(7));
        Assert.Equal(TerminationReason.Converged, result.Reason);
        AssertClose([0, 0], result, 0);
    }

    [Theory]
    [InlineData(3, 2.5)] // the reflected corner is above the worst, so contract inside, to (1/4, 1/2)
    [InlineData(1.5, 1.7)] // it is below the worst, so contract outside, to (3/4, -1/2)
    public void Minimize_WhenContractedCornerIsNoBetter_ShrinksTowardsTheBest(double reflected, double contracted)
    {
        double[] values = [0, 1, 2, reflected, contracted];
        var positions = new List<(double, double)>();

        new NelderMead<double>(1, 0.1, 1).Minimize(p =>
        {
            positions.Add((p[0], p[1]));
            return positions.Count <= 5 ? values[positions.Count - 1] : 9;
        }, new Vector<double>(2));

        Assert.Equal([(0.5, 0), (0, 0.5)], positions.Skip(5));
    }

    [Fact]
    public void Minimize_WhenStepsRunOutDuringTheCheck_CountsBothSearches()
    {
        // on a flat objective, 20 halvings bring the simplex from 1 to below 1e-6, and the check takes 20 more
        OptimizationResult<double> After(int maxIterations) =>
            new NelderMead<double>(1, 1e-6, maxIterations).Minimize(_ => 7, new Vector<double>(2));

        Assert.Equal((40, TerminationReason.Converged), (After(40).Iterations, After(40).Reason));
        Assert.Equal((30, TerminationReason.MaximumIterations), (After(30).Iterations, After(30).Reason));
    }

    [Fact]
    public void Minimize_WhenTheCheckFindsABetterPoint_ChecksThatToo()
    {
        // flat, with two small holes. The check steps to the first, (0, -1), and only a check from there meets (1, -2)
        var result = new NelderMead<double>(1, 1e-6, 1000).Minimize(
            p => (p - Vector<double>.From([1, -2])).Norm < 0.01 ? -2
                : (p - Vector<double>.From([0, -1])).Norm < 0.01 ? -1 : 0, new Vector<double>(2));

        Assert.Equal(-2, result.Value);
    }

    [Fact]
    public void Minimize_WhenStepIsTooSmallToCheckTheAnswer_ReturnsNoFurtherProgress()
    {
        // neighbouring doubles near 1e17 are 16 apart, so no new simplex with a step of 1 can be made there
        // the objective falls to 1e17 and then rises, and -x keeps the small changes near 0 that 1e17 - x would round
        var result = new NelderMead<double>(1, 1e-6, 1000).Minimize(
            p => Math.Max(-p[0], p[0] - 2e17), new Vector<double>(1));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        AssertClose([1e17], result, 16);
    }

    [Fact]
    public void Minimize_WhenGivenSinglePrecisionObjective_FindsMinimum()
    {
        var result = new NelderMead<float>(1, 1e-4f, 1000).Minimize(
            p => p.SquaredNorm, Vector<float>.From([2, -1, 3]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.Norm < 1e-3f);
    }

    [Fact]
    public void Minimize_WhenObjectiveChangesItsPosition_ContinuesFromTheRightOne()
    {
        // such as an objective that turns log settings into settings in place
        static double Changing(Vector<double> p)
        {
            var value = p.SquaredNorm;
            p[0] = Math.Exp(p[0]);
            return value;
        }

        var initial = Vector<double>.From([3, -2]);
        var optimizer = new NelderMead<double>(1, 1e-6, 50);

        var expected = optimizer.Minimize(p => p.SquaredNorm, initial);

        AssertClose(expected.Position.AsSpan().ToArray(), optimizer.Minimize(Changing, initial), 0);
        Assert.Equal([3, -2], initial.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenStartIsTheBestCorner_DoesNotShareItsVector()
    {
        var initial = new Vector<double>(2);

        var result = new NelderMead<double>(1, 1e-6, 0).Minimize(p => p.SquaredNorm, initial);

        Assert.Equal([0, 0], result.Position.AsSpan().ToArray());
        Assert.NotSame(initial, result.Position);
    }

    [Fact]
    public void Minimize_WhenArgumentsAreInvalid_Throws()
    {
        var optimizer = new NelderMead<double>(1, 1e-6, 10);

        Assert.Throws<ArgumentNullException>("objective", () => optimizer.Minimize(null!, new Vector<double>(1)));
        Assert.Throws<ArgumentException>("initial", () => optimizer.Minimize(_ => 0, new Vector<double>(0)));
        Assert.Throws<ArgumentException>(
            "initial", () => optimizer.Minimize(_ => 0, Vector<double>.From([0, double.NaN])));

        // neighbouring doubles near 1e17 are 16 apart, so a step of 1 would leave every corner in the same place
        var error = Assert.Throws<ArgumentException>(
            "initial", () => optimizer.Minimize(p => p[0], Vector<double>.From([1e17])));
        Assert.Contains("too small to move input 0", error.Message);

        // from 2^53 up, only every second whole number is a double. So 2^53 - 1 is one, but 2^53 + 1 rounds back
        Assert.Throws<ArgumentException>(
            "initial", () => optimizer.Minimize(p => p[0], Vector<double>.From([Math.Pow(2, 53)])));
    }

    [Theory]
    [InlineData(0, 1e-6, 10, "initialStep")]
    [InlineData(double.NaN, 1e-6, 10, "initialStep")]
    [InlineData(1, 0, 10, "tolerance")]
    [InlineData(1, 1, 10, "tolerance")] // the first simplex would already be small enough
    [InlineData(1, 1e-6, -1, "maxIterations")]
    public void Constructor_WhenSettingIsInvalid_ThrowsArgumentOutOfRangeException(
        double initialStep, double tolerance, int maxIterations, string name)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            name, () => new NelderMead<double>(initialStep, tolerance, maxIterations));
    }

    private static double Square(double x) => x * x;

    private static void AssertClose(double[] expected, OptimizationResult<double> actual, double tolerance) =>
        MatrixAssertions.AssertClose(expected, actual.Position, tolerance);
}
