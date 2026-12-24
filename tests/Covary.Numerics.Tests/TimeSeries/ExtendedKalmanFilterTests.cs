using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>A KalmanFilter with functions in place of matrices.</summary>
public class ExtendedKalmanFilterTests
{
    private static readonly Matrix<double> One = Matrix<double>.Identity(1);

    [Fact]
    public void Predict_WithASquare_TakesItsDerivativeAtTheMean()
    {
        var filter = new KalmanFilter([3], 0.25 * One);

        filter.Predict(s => [s[0] * s[0]], noise: One);

        // near 3 the square changes 2 * 3 = 6 times as fast, so its variance is 36 * 0.25, plus 1
        Assert.Equal(9, filter.Mean[0]);
        Assert.Equal(10, filter.Covariance[0, 0]);
    }

    [Fact]
    public void Update_WithASquare_TakesItsDerivativeAtTheMean()
    {
        var filter = new KalmanFilter([3], 0.25 * One);

        filter.Update([10], s => [s[0] * s[0]], noise: One);

        // 9 is expected, with a variance of 36 * 0.25 + 1 = 10. The gain is 6 * 0.25 / 10 = 0.15, for an error of 1
        Assert.Equal(3.15, filter.Mean[0], 1e-14);
        Assert.Equal((1 - 0.15 * 6) * 0.25, filter.Covariance[0, 0], 1e-15);
        Assert.Equal(Normal.FromVariance(9, 10).LogDensity(10), filter.LogLikelihood, 1e-14);
        Assert.Equal(1 / 10.0, filter.NormalizedInnovationSquared, 1e-15);
    }

    [Fact]
    public void Filter_WhenTheFunctionsAreLinear_IsTheSameAsWithMatrices()
    {
        var (start, noise) = (Matrix<double>.From([[2, 0.5], [0.5, 1]]), Matrix<double>.From([[0.3, 0.1], [0.1, 0.2]]));
        var (matrices, functions) = (new KalmanFilter([1, 2], start), new KalmanFilter([1, 2], start));

        // this one returns the same vector each time
        var next = new Vector<Dual>(2);
        Vector<Dual> Move(Vector<Dual> s)
        {
            (next[0], next[1]) = (s[0] + 2 * s[1], s[1]);
            return next;
        }

        foreach (var reading in new[] { new[] { 5.5, 7 }, new[] { 10, 12.5 } })
        {
            matrices.Predict(Matrix<double>.From([[1, 2], [0, 1]]), noise);
            matrices.Update(reading, Matrix<double>.From([[1, 0], [1, 1]]), noise);
            functions.Predict(Move, noise);
            functions.Update(reading, s => [s[0], s[0] + s[1]], noise);
        }

        AssertClose(matrices.Mean, functions.Mean, 1e-13);
        AssertClose(matrices.Covariance, functions.Covariance, 1e-14);
        Assert.Equal(matrices.LogLikelihood, functions.LogLikelihood, 1e-13);
        Assert.Equal(matrices.NormalizedInnovationSquared, functions.NormalizedInnovationSquared, 1e-13);
    }

    [Fact]
    public void Update_WithTheDistanceAndTheAngleOfARadar_FollowsABoat()
    {
        // the state is x, y and the speed along each, and the radar is at 0. Two seconds pass before each reading
        var boat = new KalmanFilter([1000, 500, -10, 5], Matrix<double>.Identity(4).ScaleRows([2500, 2500, 100, 100]));
        var move = Matrix<double>.From([[1, 0, 2, 0], [0, 1, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]]);
        var push = Matrix<double>.From([[2, 0, 1.5, 0], [0, 2, 0, 1.5], [1.5, 0, 2, 0], [0, 1.5, 0, 2]]);
        double[][] readings = [[1130, 0.485], [1121, 0.499], [1118, 0.52], [1105, 0.529]];
        foreach (var reading in readings)
        {
            boat.Predict(move, push);
            boat.Update(reading, DistanceAndAngle, Matrix<double>.From([[25, 0], [0, 1e-4]]));
        }

        // Python with 60 digits, with the derivatives written out by hand
        AssertClose(
            [954.19416401792985, 560.83332609551602, -7.7335644681271636, 5.4986880292257855], boat.Mean, 1e-10);
        double[] deviations = [5.9029740373953752, 8.1731177875381673, 2.1264628849281194, 2.6144536711656483];
        for (var i = 0; i < 4; i++)
        {
            Assert.Equal(deviations[i], Math.Sqrt(boat.Covariance[i, i]), 1e-11);
        }

        Assert.Equal(-4.9472449508076055, boat.LogLikelihood, 1e-10);
        Assert.Equal(0.66266811984303768, boat.NormalizedInnovationSquared, 1e-10);
    }

    [Fact]
    public void Update_WhenAnAngleJumpsByATurn_TakesTheNearestOne()
    {
        // due west the angle jumps from pi to -pi. The boat is expected just above that line, and read just below
        var boat = new KalmanFilter([-1000, 5], 100 * Matrix<double>.Identity(2));
        var expected = Math.Atan2(5, -1000);
        var angle = Math.Atan2(-5, -1000);
        var nearest = expected + Math.IEEERemainder(angle - expected, Math.Tau);

        boat.Update([1000, nearest], DistanceAndAngle, Matrix<double>.From([[25, 0], [0, 1e-4]]));

        // 10 m across at 1000 m is 0.01, with a variance of 1e-4 from the start and as much from the reading. So the
        // boat goes half of the way, to about 0. With the angle of -3.14 it would be 3 km off
        Assert.Equal(0, boat.Mean[1], 0.01);
        Assert.Equal(0.5, boat.NormalizedInnovationSquared, 0.001);
    }

    [Fact]
    public void Filter_ForAPendulum_IsAsSureAsItShouldBe()
    {
        // 100 pendulums of 1 m, let go at about 1 radian. The angle is read every 0.05 seconds, and is off by 0.1
        const double dt = 0.05;
        const double push = 1e-3;
        var random = new Random(1);
        var (inside, checks) = (0, 0);
        var innovations = 0.0;
        for (var run = 0; run < 100; run++)
        {
            double[] state = [Normal.FromVariance(1, 0.04).Sample(random), 0];
            var pendulum = new KalmanFilter([1, 0], Matrix<double>.From([[0.04, 0], [0, 0]]));
            for (var i = 0; i < 40; i++)
            {
                state =
                [
                    state[0] + dt * state[1],
                    state[1] - dt * 9.81 * Math.Sin(state[0]) + Normal.FromVariance(0, push).Sample(random)
                ];
                pendulum.Predict(
                    s => [s[0] + dt * s[1], s[1] - dt * 9.81 * Dual.Sin(s[0])],
                    Matrix<double>.From([[0, 0], [0, push]]));
                pendulum.Update(
                    [Normal.FromVariance(state[0], 0.01).Sample(random)], Matrix<double>.From([[1, 0]]), 0.01 * One);

                checks++;
                innovations += pendulum.NormalizedInnovationSquared;
                var deviation = Math.Sqrt(pendulum.Covariance[1, 1]);
                if (Math.Abs(state[1] - pendulum.Mean[1]) < 1.96 * deviation) inside++;
            }
        }

        // the speed is never read, and is within 1.96 standard deviations of the mean 95% of the time
        Assert.Equal(0.95, (double)inside / checks, 0.02);
        Assert.Equal(1, innovations / checks, 0.05);
    }

    [Fact]
    public void NormalizedInnovationSquared_WhenTheTrackIsLost_IsTooHighForChance()
    {
        // still boats, read by the radar of the test above. One start is right to 20 m, and one is 600 m off
        var random = new Random(1);
        var (good, lost) = (HighestFrom([910, 110]), HighestFrom([400, 500]));

        Assert.True(new ChiSquared(2).ProbabilityAbove(good) > 0.001);
        Assert.True(new ChiSquared(2).ProbabilityAbove(lost) < 1e-9);

        double HighestFrom(double[] start)
        {
            var boat = new KalmanFilter(start, 400 * Matrix<double>.Identity(2));
            var highest = 0.0;
            for (var i = 0; i < 20; i++)
            {
                double[] reading =
                [
                    Normal.FromVariance(Math.Sqrt(900 * 900 + 100 * 100), 25).Sample(random),
                    Normal.FromVariance(Math.Atan2(100, 900), 1e-4).Sample(random)
                ];
                boat.Update(reading, DistanceAndAngle, Matrix<double>.From([[25, 0], [0, 1e-4]]));
                highest = Math.Max(highest, boat.NormalizedInnovationSquared);
            }

            return highest;
        }
    }

    [Fact]
    public void Filter_WhenAFunctionIsNotUsable_ThrowsAndChangesNothing()
    {
        var identity = Matrix<double>.Identity(2);
        var filter = new KalmanFilter([0, 4], identity);
        static Dual Distance(Dual x, Dual y) => Dual.Sqrt(x * x + y * y);

        var error = Assert.Throws<CalculationException>(
            () => filter.Predict(s => [Dual.Log(s[0] - 1), s[1]], identity));
        Assert.Contains("transition or its derivatives are not finite at [0, 4]", error.Message);
        Assert.Throws<CalculationException>(() => filter.Predict(s => [Dual.Sqrt(s[0]), s[1]], identity));
        Assert.Throws<CalculationException>(() => filter.Update([1], s => [1 / s[0]], One));

        // the distance from where we expect it grows in every direction, so a reading of 1 does not say which way
        error = Assert.Throws<CalculationException>(() => filter.Update([1], s => [Distance(s[0], s[1] - 4)], One));
        Assert.Contains("Every derivative of observation value 0 is 0", error.Message);

        Assert.Throws<ArgumentException>("transition", () => filter.Predict(s => [s[0]], identity));
        Assert.Throws<ArgumentException>("observation", () => filter.Update([1, 2], s => [s[0]], identity));
        Assert.Throws<ArgumentException>("reading", () => filter.Update([double.NaN], s => [s[0]], One));
        Assert.Throws<ArgumentException>("noise", () => filter.Update([1], s => [s[0]], identity));
        Assert.Throws<ArgumentNullException>(
            "transition", () => filter.Predict((Func<Vector<Dual>, Vector<Dual>>)null!, identity));

        Assert.Equal([0, 4], filter.Mean.ToArray());
        AssertRows(filter.Covariance, [1, 0], [0, 1]);
        Assert.Equal(double.NaN, filter.NormalizedInnovationSquared);
    }

    /// <summary>What a radar at 0 reads for a state that starts with x and y.</summary>
    private static Vector<Dual> DistanceAndAngle(Vector<Dual> state)
    {
        var (x, y) = (state[0], state[1]);
        var squared = x * x + y * y;

        // the angle of (x, y) changes by (x * dy - y * dx) / (x^2 + y^2)
        var turn = (x.Value * y.Derivative - y.Value * x.Derivative) / squared.Value;

        return [Dual.Sqrt(squared), new Dual(Math.Atan2(y.Value, x.Value), turn)];
    }
}
