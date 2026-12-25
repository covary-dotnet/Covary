using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class AdamTests
{
    [Fact]
    public void Minimize_WhenGivenOneIteration_ScalesEachCoordinateIndependently()
    {
        // after one step, the corrected moments are g and g^2, so a step is 1.5 * g / (|g| + 1)
        // from 2 that is 1.5 * 2 / 3 = 1, and from -5 it is 1.5 * -5 / 6 = -1.25
        var optimizer = new Adam<double>(1.5, 1e-8, 1, 0.5, 0.25, 1);
        var initial = Vector<double>.From([2, -5, 0]);

        var result = optimizer.Minimize(Quadratic, initial);

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal([1, -3.75, 0], result.Position.AsSpan().ToArray());
        Assert.Equal([2, -5, 0], initial.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenGivenTwoIterations_UsesUncorrectedMomentHistory()
    {
        // the gradients are 2 and 1, so the first step reaches 1
        // m = 0.5 * (0.5 * 2) + 0.5 * 1 = 1, and corrected 1 / (1 - 0.5^2) = 4 / 3
        // v = 0.25 * (0.75 * 4) + 0.75 * 1 = 1.5, and corrected 1.5 / (1 - 0.25^2) = 1.6
        // so the second step is 1.5 * 4 / 3 / (root(1.6) + 1) = 2 / (root(1.6) + 1)
        var optimizer = new Adam<double>(1.5, 1e-8, 2, 0.5, 0.25, 1);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([2]));

        var expected = 1 - 2 / (Math.Sqrt(1.6) + 1);
        Assert.Equal(expected, result.Position[0], precision: 12);
        Assert.Equal(expected * expected / 2, result.Value, precision: 12);
        Assert.Equal(expected, result.Gradient![0], precision: 12);
    }

    [Fact]
    public void Minimize_WhenBothBetasAre0_UsesOnlyTheLatestGradient()
    {
        // each step is then g / (|g| + 1), with nothing left of the gradients before it
        // from 3 that is 3 - 3 / 4 = 9 / 4, and then 9 / 4 - (9 / 4) / (13 / 4) = 9 / 4 - 9 / 13 = 81 / 52
        var optimizer = new Adam<double>(1, 1e-8, 2, beta1: 0, beta2: 0, epsilon: 1);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([3]));

        Assert.Equal(81.0 / 52, result.Position[0], 1e-14);
    }

    [Fact]
    public void Minimize_WhenAGradientIsAsSmallAsTheUsualEpsilon_MovesHalfTheLearningRate()
    {
        // for 1e-8 * x, the first step is 0.1 * 1e-8 / (1e-8 + 1e-8) = 0.05
        var optimizer = new Adam<double>(learningRate: 0.1, tolerance: 1e-12, maxIterations: 1);

        var result = optimizer.Minimize(
            p => new Evaluation<double>(1e-8 * p[0], Vector<double>.From([1e-8])), Vector<double>.From([1]));

        Assert.Equal(0.95, result.Position[0], 1e-12);
    }

    [Fact]
    public void Minimize_WhenGivenQuadratic_FindsMinimum()
    {
        var optimizer = new Adam<double>(0.1, 1e-8, 1000);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([3, -2]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.True(result.Position.Norm <= 1e-8);
    }

    [Fact]
    public void Minimize_WhenInitialVectorChangesAfterwards_LeavesResultUnchanged()
    {
        var optimizer = new Adam<double>(0.1, 1e-8, 0);
        var initial = Vector<double>.From([1, 2]);

        var result = optimizer.Minimize(Quadratic, initial);
        initial[0] = 100;

        Assert.Equal(0, result.Iterations);
        Assert.Equal([1, 2], result.Position.AsSpan().ToArray());
    }

    [Theory]
    [InlineData(double.NaN, 0)]
    [InlineData(1, double.PositiveInfinity)]
    public void Minimize_WhenEvaluationIsNotFinite_ReturnsNumericalFailure(double value, double gradient)
    {
        var optimizer = new Adam<double>(0.1, 1e-8, 5);

        var result = optimizer.Minimize(
            _ => new Evaluation<double>(value, Vector<double>.From([gradient])), new Vector<double>(1));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenGradientLengthDiffers_ThrowsArgumentException()
    {
        var optimizer = new Adam<double>(0.1, 1e-8, 5);

        Assert.Throws<ArgumentException>("objective", () =>
            optimizer.Minimize(_ => new Evaluation<double>(1, new Vector<double>(1)), new Vector<double>(2)));
    }

    [Theory]
    [InlineData(0, 1e-8, 100, "learningRate")]
    [InlineData(double.NaN, 1e-8, 100, "learningRate")]
    [InlineData(0.1, 0, 100, "tolerance")]
    [InlineData(0.1, double.PositiveInfinity, 100, "tolerance")]
    [InlineData(0.1, 1e-8, -1, "maxIterations")]
    public void Constructor_WhenRateToleranceOrIterationsAreInvalid_ThrowsArgumentOutOfRangeException(
        double learningRate, double tolerance, int maxIterations, string parameter)
    {
        Assert.Throws<ArgumentOutOfRangeException>(parameter,
            () => new Adam<double>(learningRate, tolerance, maxIterations));
    }

    [Theory]
    [InlineData(-0.1, 0.9, 1e-8, "beta1")]
    [InlineData(1, 0.9, 1e-8, "beta1")]
    [InlineData(0.9, double.NaN, 1e-8, "beta2")]
    [InlineData(0.9, 1, 1e-8, "beta2")]
    [InlineData(0.9, 0.999, 0, "epsilon")]
    public void Constructor_WhenSettingsAreInvalid_ThrowsArgumentOutOfRangeException(
        double beta1, double beta2, double epsilon, string parameter)
    {
        Assert.Throws<ArgumentOutOfRangeException>(parameter,
            () => new Adam<double>(0.1, 1e-8, 100, beta1, beta2, epsilon));
    }

    private static Evaluation<double> Quadratic(Vector<double> position) =>
        new(position.SquaredNorm / 2, position);
}
