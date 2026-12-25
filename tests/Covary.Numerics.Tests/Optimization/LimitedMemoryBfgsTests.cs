using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Tests.Optimization.TestObjectives;

namespace Covary.Numerics.Tests.Optimization;

public class LimitedMemoryBfgsTests
{
    [Fact]
    public void Minimize_WhenGivenTwoDimensionalQuadratic_FollowsTheUpdateFormula()
    {
        // the example of BfgsTests: f = (a^2 + 2 * b^2) / 2 from (0.4, 0.4), where the first step reaches (0, -0.4)
        // s = -0.4 * (1, 2) and y = -0.4 * (1, 4), so the scale is s . y / y . y = 9/17
        // Bfgs has H = 1/81 * [ 80 -20 ] + 1/81 * [ 9 18 ], and here the scale multiplies the first matrix
        //                     [-20   5 ]          [18 36 ]
        // p = -H * (0, -0.8) = 0.8/81 * (-20 * 9/17 + 18, 5 * 9/17 + 36) = 0.8/153 * (14, 73)
        // so the second step reaches (11.2/153, 58.4/153 - 0.4) = (11.2/153, -2.8/153)
        var result = new LimitedMemoryBfgs<double>(1e-8, 2).Minimize(
            p => new Evaluation<double>((p[0] * p[0] + 2 * p[1] * p[1]) / 2, Vector<double>.From([p[0], 2 * p[1]])),
            Vector<double>.From([0.4, 0.4]));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(11.2 / 153, result.Position[0], precision: 14);
        Assert.Equal(-2.8 / 153, result.Position[1], precision: 14);
    }

    [Fact]
    public void Minimize_WhenThereAreMoreStepsThanItKeeps_MatchesTheMatrixOfTheLastTen()
    {
        // f = 1/2 * sum of c * x^2 with c = 1, 2, ... 8, so g = c * x
        var curvatures = Vector<double>.Create(8, i => i + 1);
        var positions = new List<Vector<double>>();

        var result = new LimitedMemoryBfgs<double>(1e-8, 15).Minimize(p =>
        {
            positions.Add(p);
            return Quadratic(curvatures, p);
        }, Vector<double>.Create(8, _ => 1));

        Assert.Equal(15, result.Iterations);
        Assert.Equal(16, positions.Count); // no step was halved, so each position is the last one - H * g

        for (var k = 1; k < 15; k++)
        {
            var steps = Enumerable.Range(0, k).TakeLast(10).Select(i => positions[i + 1] - positions[i]).ToArray();
            var gradient = curvatures.PointwiseMultiply(positions[k]);
            var expected = positions[k] - InverseHessian(steps, curvatures) * gradient;

            Assert.True((expected - positions[k + 1]).Norm <= 1e-12);
        }
    }

    [Fact]
    public void Minimize_WhenThereAreThousandsOfUnknowns_FindsTheMinimumOfRosenbrock()
    {
        // 1,000 copies of the valley, each from its own start
        var random = new Random(1);
        var initial = Vector<double>.Create(2000, _ => 4 * random.NextDouble() - 2);

        var result = new LimitedMemoryBfgs<double>(1e-6, 1000).Minimize(Rosenbrock, initial);

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.All(result.Position.AsSpan().ToArray(), x => Assert.Equal(1, x, precision: 5));
    }

    [Fact]
    public void Minimize_WhenUnknownsPullOnEachOther_FindsTheExactAnswer()
    {
        // beads on a string with fixed ends, where a weight w pulls each one down:
        // f = 1/2 * sum of (x_i+1 - x_i)^2 + w * sum of x_i, so x_i-1 - 2 * x_i + x_i+1 = w
        // the answer is the parabola -w * i * (n + 1 - i) / 2, where i counts from 1
        const int n = 100;
        const double weight = 1e-4;

        var result = new LimitedMemoryBfgs<double>(1e-8, 5000).Minimize(p =>
        {
            double At(int i) => i < 0 || i == n ? 0 : p[i];
            var value = Enumerable.Range(0, n + 1).Sum(i => Math.Pow(At(i) - At(i - 1), 2) / 2 + weight * At(i));

            return new Evaluation<double>(
                value, Vector<double>.Create(n, i => 2 * At(i) - At(i - 1) - At(i + 1) + weight));
        }, new Vector<double>(n));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        for (var i = 1; i <= n; i++)
        {
            Assert.Equal(-weight * i * (n + 1 - i) / 2, result.Position[i - 1], tolerance: 1e-5);
        }
    }

    [Fact]
    public void Minimize_WhenGivenLogisticRegression_MatchesNewtonsMethod()
    {
        // hours of study, and who passed. The answer is from Newton's method with 30 digits, in Python with mpmath
        double[] hours = [1, 2, 3, 4, 5, 6];
        double[] passed = [0, 0, 1, 0, 1, 1];

        var result = new LimitedMemoryBfgs<double>(1e-7, 100).Minimize(p =>
        {
            var evaluation = new Evaluation<double>(0, new Vector<double>(2));
            for (var i = 0; i < hours.Length; i++)
            {
                var score = p[0] + p[1] * hours[i];
                var error = 1 / (1 + Math.Exp(-score)) - passed[i];
                evaluation = new Evaluation<double>(
                    evaluation.Value + Math.Log(1 + Math.Exp(score)) - passed[i] * score,
                    evaluation.Gradient + Vector<double>.From([error, error * hours[i]]));
            }

            return evaluation;
        }, new Vector<double>(2));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(-4.249096550479971, result.Position[0], precision: 5);
        Assert.Equal(1.214027585851420, result.Position[1], precision: 5);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1e6)]
    public void Minimize_WhenTheUnitsChange_FindsTheMinimum(double unit)
    {
        // x is measured in a unit, so the slope is 1 / unit times as large and the curvature 1 / unit^2 times
        var curvatures = Vector<double>.From([1, 10, 100]) / (unit * unit);

        var result = new LimitedMemoryBfgs<double>(1e-8 / unit, 2000).Minimize(
            p => Quadratic(curvatures, p), Vector<double>.From([unit, unit, unit]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.Norm <= 1e-8 * unit);
    }

    [Fact]
    public void Minimize_WhenObjectiveCurvesDownwards_ForgetsThatStep()
    {
        // f = -x^2 / 2 is the top of a hill, with no value from 3 on. The first step goes from 1 to 2, as 3 is too far
        // so s = 1 and y = -1, and s . y is negative
        // without that step H = 1, so p = 2, which is cut to 1. That reaches 3, where f has no value, so half: 2.5
        // the update would give H = -1, which points back uphill
        var result = new LimitedMemoryBfgs<double>(1e-8, 2).Minimize(
            p => new Evaluation<double>(p[0] < 3 ? -p[0] * p[0] / 2 : double.NaN, -p), Vector<double>.From([1]));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(2.5, result.Position[0]);
    }

    [Fact]
    public void Minimize_WhenNoStepLowersTheObjective_ReturnsNoFurtherProgressAtBestPosition()
    {
        // f = 1 + |x|, with a gradient that is wrong from 0 downwards. A step of 1 is
        // still steep, so the first step doubles to 2 and reaches 0. From there every step goes up
        var result = new LimitedMemoryBfgs<double>(1e-8, 50).Minimize(
            p => new Evaluation<double>(1 + Math.Abs(p[0]), Vector<double>.From([1])), Vector<double>.From([2]));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal(0, result.Position[0]);
        Assert.Equal(1, result.Value);
    }

    [Fact]
    public void Minimize_WhenGivenSinglePrecisionObjective_FindsMinimum()
    {
        var curvatures = Vector<float>.From([1, 10, 100]);

        var result = new LimitedMemoryBfgs<float>(1e-4f, 100).Minimize(
            p => Quadratic(curvatures, p), Vector<float>.From([2, -1, 3]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.Norm <= 1e-4f);
    }

    [Fact]
    public void Minimize_WhenNoStepIsAllowed_ReturnsACopyOfTheStart()
    {
        var initial = Vector<double>.From([-1.2, 1]);

        var result = new LimitedMemoryBfgs<double>(1e-6, 0).Minimize(Rosenbrock, initial);

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal([-1.2, 1], result.Position.AsSpan().ToArray());
        Assert.NotSame(initial, result.Position);
    }

    [Theory]
    [InlineData(double.NaN, 0)]
    [InlineData(double.NegativeInfinity, 1)]
    [InlineData(1, double.NaN)]
    public void Minimize_WhenInitialEvaluationIsNotFinite_ReturnsNumericalFailure(double value, double gradient)
    {
        var result = new LimitedMemoryBfgs<double>(1e-6, 5).Minimize(
            _ => new Evaluation<double>(value, Vector<double>.From([gradient])), new Vector<double>(1));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenToleranceIsInvalid_ThrowsArgumentOutOfRangeException(double tolerance)
    {
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new LimitedMemoryBfgs<double>(tolerance, 100));
    }

    [Fact]
    public void Constructor_WhenMaximumIterationsIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new LimitedMemoryBfgs<double>(1e-6, -1));
    }

    // f = 1/2 * sum of c * x^2, so g = c * x
    private static Evaluation<T> Quadratic<T>(Vector<T> curvatures, Vector<T> point)
        where T : System.Numerics.IFloatingPointIeee754<T>
    {
        var gradient = curvatures.PointwiseMultiply(point);
        return new Evaluation<T>(gradient.Dot(point) / T.CreateChecked(2), gradient);
    }

    /// <summary>H as a matrix, from the scale of the last step and the update of Bfgs for each step.</summary>
    private static Matrix<double> InverseHessian(Vector<double>[] steps, Vector<double> curvatures)
    {
        var identity = Matrix<double>.Identity(curvatures.Length);
        var lastChange = curvatures.PointwiseMultiply(steps[^1]);

        var h = steps[^1].Dot(lastChange) / lastChange.SquaredNorm * identity;
        foreach (var s in steps)
        {
            var y = curvatures.PointwiseMultiply(s);
            var rho = 1 / s.Dot(y);
            var forget = identity - rho * s.OuterProduct(y);
            h = forget * h * forget.Transpose() + rho * s.OuterProduct(s);
        }

        return h;
    }
}
