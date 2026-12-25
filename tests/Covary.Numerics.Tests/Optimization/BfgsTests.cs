using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Tests.Optimization.TestObjectives;

namespace Covary.Numerics.Tests.Optimization;

public class BfgsTests
{
    [Fact]
    public void Minimize_WhenGivenOneDimensionalQuadratic_LearnsItsCurvatureInOneStep()
    {
        // f = 2 * x^2, so the slope is 4 * x and the curvature is 4
        // at x = 2 the slope is 8. The first step is cut to a length of 1, so x = 1 and the slope is 4
        // s = -1 and y = 4 - 8 = -4, so H = s / y = 1/4, the exact inverse of the curvature
        // p = -1/4 * 4 = -1, so x = 0, which is the minimum
        var positions = new List<double>();

        var result = new Bfgs<double>(1e-8, 10).Minimize(p =>
        {
            positions.Add(p[0]);
            return new Evaluation<double>(2 * p[0] * p[0], 4.0 * p);
        }, Vector<double>.From([2]));

        Assert.Equal([2, 1, 0], positions);
        Assert.Equal(2, result.Iterations);
        Assert.Equal(TerminationReason.Converged, result.Reason);
    }

    [Fact]
    public void Minimize_WhenGivenTwoDimensionalQuadratic_FollowsTheUpdateFormula()
    {
        // f = (a^2 + 2 * b^2) / 2, so g = (a, 2b)
        // from (0.4, 0.4), g = (0.4, 0.8) and H = I, so the first step reaches (0, -0.4), where g = (0, -0.8)
        // s = -0.4 * (1, 2), y = -0.4 * (1, 4) and s . y = 0.16 * 9
        // I - rho * s * y^T = 1/9 * [ 8 -4 ]     rho * s * s^T = 1/9 * [ 1 2 ]
        //                           [-2  1 ]                           [ 2 4 ]
        // H = 1/81 * [ 80 -20 ] + 1/81 * [ 9 18 ] = 1/81 * [ 89 -2 ]
        //            [-20   5 ]          [18 36 ]          [ -2 41 ]
        // p = -H * (0, -0.8) = 0.8/81 * (-2, 41), so the second step reaches (-1.6/81, 0.4/81)
        var result = new Bfgs<double>(1e-8, 2).Minimize(
            p => new Evaluation<double>((p[0] * p[0] + 2 * p[1] * p[1]) / 2, Vector<double>.From([p[0], 2 * p[1]])),
            Vector<double>.From([0.4, 0.4]));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(-1.6 / 81, result.Position[0], precision: 14);
        Assert.Equal(0.4 / 81, result.Position[1], precision: 14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(100)] // the last falls are too small to show next to 100
    public void Minimize_WhenGivenRosenbrock_FindsMinimum(double offset)
    {
        // a long curved valley, where gradient descent needs thousands of steps
        var result = new Bfgs<double>(1e-8, 100).Minimize(p =>
        {
            var evaluation = Rosenbrock(p);
            return evaluation with { Value = evaluation.Value + offset };
        }, Vector<double>.From([-1.2, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Position[0], precision: 7);
        Assert.Equal(1, result.Position[1], precision: 7);
    }

    [Fact]
    public void Minimize_WhenGivenSinglePrecisionObjective_FindsMinimum()
    {
        var result = new Bfgs<float>(1e-5f, 10).Minimize(
            p => new Evaluation<float>(p.SquaredNorm, 2f * p), Vector<float>.From([2, -1, 3]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.Norm <= 1e-5f);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Minimize_WhenTrialStepIsNotFinite_ShortensTheStep(double outside)
    {
        // f = x - log(x) has its minimum at 1 and does not exist below 0.
        // it is almost straight at x = 4, so the learned curvature is small and the second step jumps below 0
        var positions = new List<double>();

        var result = new Bfgs<double>(1e-7, 50).Minimize(p =>
        {
            positions.Add(p[0]);
            var value = p[0] > 0 ? p[0] - Math.Log(p[0]) : outside;

            return new Evaluation<double>(value, Vector<double>.From([1 - 1 / p[0]]));
        }, Vector<double>.From([4]));

        Assert.Contains(positions, x => x < 0);
        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Position[0], precision: 6);
    }

    [Fact]
    public void Minimize_WhenStillSteepAtTheEndOfTheStep_DoublesIt()
    {
        // f = x^2 / 2, so the slope is x. The first step from 32 is cut to a length of 1
        // the slope is 31 there and 30 after a step of 2, both more than 0.9 * 32 = 28.8. After a step of 4 it is 28
        var positions = new List<double>();

        new Bfgs<double>(1e-8, 10).Minimize(p =>
        {
            positions.Add(p[0]);
            return new Evaluation<double>(p[0] * p[0] / 2, p);
        }, Vector<double>.From([32]));

        Assert.Equal([32, 31, 30, 28, 0], positions);
    }

    [Fact]
    public void Minimize_WhenTheDoubledStepIsHigher_KeepsTheShorterOne()
    {
        // f is 0 at 0, -1 at 1 and -1/2 further on. The slope says -1 everywhere, so the step to 1 is doubled
        // the end of that is lower than the start, but higher than the end of the first step
        var result = new Bfgs<double>(1e-8, 1).Minimize(
            p => new Evaluation<double>(p[0] switch { 0 => 0, 1 => -1, _ => -0.5 }, Vector<double>.From([-1])),
            new Vector<double>(1));

        Assert.Equal(1, result.Position[0]);
        Assert.Equal(-1, result.Value);
    }

    [Fact]
    public void Minimize_WhenObjectiveCurvesDownwardsForLong_TakesLongSteps()
    {
        // f = log(1 + x^2) has a slope of about 2 / x and curves downwards above 1, so there is no curvature to learn
        // steps as long as the slope would need about x^2 / 4 = 2,500 of them to come down from 100
        var evaluations = 0;

        var result = new Bfgs<double>(1e-6, 100).Minimize(p =>
        {
            evaluations++;
            return new Evaluation<double>(Math.Log(1 + p[0] * p[0]), 2 / (1 + p[0] * p[0]) * p);
        }, Vector<double>.From([100]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Position[0], precision: 6);
        Assert.True(evaluations <= 50);
    }

    [Fact]
    public void Minimize_WhenTheMinimumIsAMillionAway_FindsTheDistanceOnlyOnce()
    {
        // a bowl around (1e6, ..., 1e6) for 40 inputs. The first step has a length of 1, and the search doubles it
        // about 20 times, as 2^20 is a million. The later steps start from that length, and not from 1 again
        var minimum = Vector<double>.Create(40, _ => 1e6);
        var evaluations = 0;

        var result = new Bfgs<double>(1, 100).Minimize(p =>
        {
            evaluations++;
            return new Evaluation<double>((p - minimum).SquaredNorm / 2, p - minimum);
        }, new Vector<double>(40));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True((result.Position - minimum).Norm <= 1);
        Assert.True(evaluations <= 100);
    }

    [Fact]
    public void Minimize_WhenTheFirstStepHardlyMovesAnInput_DoesNotJumpInItNext()
    {
        // f = 100 * log(cosh(x)) + 5000 * y^2, so g = (100 * tanh(x), 10000y), with its minimum at (0, 0)
        // from (3, 1), g is about (100, 10000), so the first step is almost only in y
        // the slope of 100 along x is still there after it, but the minimum is 3 away, and not 100
        var furthest = 0.0;

        var result = new Bfgs<double>(1e-6, 50).Minimize(p =>
        {
            furthest = Math.Max(furthest, Math.Abs(p[0]));
            return new Evaluation<double>(
                100 * Math.Log(Math.Cosh(p[0])) + 5000 * p[1] * p[1],
                Vector<double>.From([100 * Math.Tanh(p[0]), 10_000 * p[1]]));
        }, Vector<double>.From([3, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.InRange(furthest, 3, 10);
    }

    [Fact]
    public void Minimize_WhenOneInputIsVerySteepAtFirst_StillMovesTheOther()
    {
        // f = e^x - 2x + y^2, so g = (e^x - 2, 2y), with its minimum at (log(2), 0)
        // the curvature along x is e^45 at the start, so H gets an entry near 1e-20 beside the 1 it starts with for y
        // rounding error of 1e-16 in the small one would spoil the next steps
        var result = new Bfgs<double>(1e-6, 200).Minimize(
            p => new Evaluation<double>(
                Math.Exp(p[0]) - 2 * p[0] + p[1] * p[1], Vector<double>.From([Math.Exp(p[0]) - 2, 2 * p[1]])),
            Vector<double>.From([45, 25]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(Math.Log(2), result.Position[0], precision: 6);
        Assert.Equal(0, result.Position[1], precision: 6);
    }

    [Fact]
    public void Minimize_WhenNoStepLowersTheObjective_ReturnsNoFurtherProgressAtBestPosition()
    {
        // f = 1 + |x|, with a gradient that is wrong from 0 downwards. A step of 1 is
        // still steep, so the first step doubles to 2 and reaches 0. From there every step goes up
        var result = new Bfgs<double>(1e-8, 50).Minimize(
            p => new Evaluation<double>(1 + Math.Abs(p[0]), Vector<double>.From([1])), Vector<double>.From([2]));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal(0, result.Position[0]);
        Assert.Equal(1, result.Value);
        Assert.Equal(1, result.Gradient![0]);
    }

    [Fact]
    public void Minimize_WhenObjectiveCurvesDownwards_KeepsTheOldInverseHessian()
    {
        // f = -x^2 / 2 is the top of a hill, with no value from 3 on. The first step goes from 1 to 2, as 3 is too far
        // so s = 1 and y = -1, and s . y is negative
        // keeping H = 1 gives p = 2, which is cut to 1. That reaches 3, where f has no value, so half: 2.5
        // the update would give H = -1, which points back uphill
        var result = new Bfgs<double>(1e-8, 2).Minimize(
            p => new Evaluation<double>(p[0] < 3 ? -p[0] * p[0] / 2 : double.NaN, -p), Vector<double>.From([1]));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(2.5, result.Position[0]);
    }

    [Fact]
    public void Minimize_WhenCurvatureIsLostInRounding_KeepsTheOldInverseHessian()
    {
        // f = -x + x^2 / 2 + k * (x * y + y^2 / 2) with k = 2^30, so g = (-1 + x + k * y, k * (x + y))
        // from (0, 0) to (1, 0), s = (1, 0) and y = (1, k), so s . y = 1 is tiny next to |s| * |y| = 2^30
        // keeping H = I gives p = -g = (0, -k), which is cut to a length of 1 and reaches (1, -1)
        // the update would give p = (1, -1 / k)
        const double k = 1 << 30;

        var result = new Bfgs<double>(1e-8, 2).Minimize(
            p => new Evaluation<double>(
                -p[0] + p[0] * p[0] / 2 + k * (p[0] * p[1] + p[1] * p[1] / 2),
                Vector<double>.From([-1 + p[0] + k * p[1], k * (p[0] + p[1])])),
            new Vector<double>(2));

        Assert.Equal([1, -1], result.Position.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenMinimumIsAFractionOfTheFirstStep_FindsIt()
    {
        // f = 100 + 5e11 * x^2 has a slope of 1 at x = 1e-12, so the first step is 1e12 times too long.
        // the fall that is left is 5e-13, which still shows next to 100
        var result = new Bfgs<double>(1e-2, 10).Minimize(
            p => new Evaluation<double>(100 + 5e11 * p[0] * p[0], 1e12 * p), Vector<double>.From([1e-12]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
    }

    [Fact]
    public void Minimize_WhenWholeStepGainsAlmostNothing_HalvesIt()
    {
        // f = c / 2 * x^2 with c = 1.99999. From 0.4 the whole step crosses over to -0.399996, where f is lower by only
        // 3e-6. The slope promises 0.64, and a share of 1e-4 is 6e-5. Half the step reaches 0.4 * (1 - c / 2) = 2e-6
        const double c = 1.99999;

        var result = new Bfgs<double>(1e-9, 1).Minimize(
            p => new Evaluation<double>(c * p[0] * p[0] / 2, c * p), Vector<double>.From([0.4]));

        Assert.Equal(2e-6, result.Position[0], tolerance: 1e-15);
    }

    [Fact]
    public void Minimize_WhenNothingAroundTheStartIsFinite_GivesUpAtRoundingError()
    {
        // RoundingError is 2^-52, so the lengths are 1, 1/2, ... 2^-51: 52 trials after the start
        var evaluations = 0;

        var result = new Bfgs<double>(1e-8, 50).Minimize(p =>
        {
            evaluations++;
            return new Evaluation<double>(p[0] == 0 ? 0 : double.NaN, Vector<double>.From([1]));
        }, new Vector<double>(1));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(53, evaluations);
    }

    [Fact]
    public void Minimize_WhenStepIsTooSmallToMove_ReturnsNoFurtherProgress()
    {
        // neighbouring numbers near 1e17 are 16 apart, so a step of 1 rounds back to where it started
        var result = new Bfgs<double>(1e-8, 50).Minimize(
            p => new Evaluation<double>(p[0], Vector<double>.From([1])), Vector<double>.From([1e17]));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenShortenedStepsGainNothing_ReturnsNoFurtherProgress()
    {
        // flat close by and higher further away, with a gradient that promises a fall
        var result = new Bfgs<double>(1e-8, 50).Minimize(
            p => new Evaluation<double>(p[0] < -0.1 ? 101 : 100, Vector<double>.From([1])), new Vector<double>(1));

        Assert.Equal(TerminationReason.NoFurtherProgress, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenGivenInitialVector_LeavesInputUnchangedAndSharesNothing()
    {
        var initial = Vector<double>.From([-1.2, 1]);

        new Bfgs<double>(1e-6, 5).Minimize(Rosenbrock, initial);
        var unmoved = new Bfgs<double>(1e-6, 0).Minimize(Rosenbrock, initial);

        Assert.Equal([-1.2, 1], initial.AsSpan().ToArray());
        Assert.NotSame(initial, unmoved.Position);
    }

    [Theory]
    [InlineData(double.NaN, 0)]
    [InlineData(double.NegativeInfinity, 1)]
    [InlineData(1, double.NaN)]
    public void Minimize_WhenInitialEvaluationIsNotFinite_ReturnsNumericalFailure(double value, double gradient)
    {
        var result = new Bfgs<double>(1e-6, 5).Minimize(
            _ => new Evaluation<double>(value, Vector<double>.From([gradient])), new Vector<double>(1));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenTrialGradientLengthDiffers_ThrowsArgumentException()
    {
        // right at the start, wrong at the first trial
        Assert.Throws<ArgumentException>("objective", () => new Bfgs<double>(1e-6, 5).Minimize(
            p => new Evaluation<double>(p[0], p[0] == 0 ? Vector<double>.From([1]) : new Vector<double>(2)),
            new Vector<double>(1)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenToleranceIsInvalid_ThrowsArgumentOutOfRangeException(double tolerance)
    {
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new Bfgs<double>(tolerance, 100));
    }

    [Fact]
    public void Constructor_WhenMaximumIterationsIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new Bfgs<double>(1e-6, -1));
    }
}
