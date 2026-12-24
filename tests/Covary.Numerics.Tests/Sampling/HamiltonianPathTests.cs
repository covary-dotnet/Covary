using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Sampling;

public class HamiltonianPathTests
{
    [Fact]
    public void Leap_WhenWorkedByHand_GoesThereAndBack()
    {
        // for e^(-x^2 / 2) the gradient is -x. From x = 1 at rest: p = -1/2, x = 1 - 1/2, p = -1/2 - 1/4
        static Evaluation<double> Normal(Vector<double> x) => new(-x[0] * x[0] / 2, -x);
        var path = new HamiltonianPath(Normal, Matrix<double>.Identity(1), stepSize: 1, new Random(1));
        var start = new HamiltonianPath.State([1], [0], Normal([1]));

        var there = path.Leap(start, step: 1);
        Assert.Equal((0.5, -0.75), (there.Position[0], there.Momentum[0]));
        Assert.Equal((1 / 2.0, 13 / 32.0), (start.Energy, there.Energy));

        var back = path.Leap(there, step: -1);
        Assert.Equal((1, 0), (back.Position[0], back.Momentum[0]));
    }

    [Fact]
    public void Leap_WhenTheShapeIsThatOfTheDensity_IsTheStepOfAStandardNormal()
    {
        // two unknowns with the covariance L * L^T, for L = [2, 0; 3, 1]. With x = L * u, the log density is -u . u / 2
        var shape = Matrix<double>.From([[2, 0], [3, 1]]);
        var inverse = Matrix<double>.From([[0.5, 0], [-1.5, 1]]);
        Evaluation<double> Density(Vector<double> x)
        {
            var u = inverse * x;
            return new Evaluation<double>(-u.Dot(u) / 2, -(inverse.Transpose() * u));
        }

        // so u = (1, -2) moves to a half of that, as above
        var path = new HamiltonianPath(Density, shape, stepSize: 1, new Random(1));
        var start = shape * Vector<double>.From([1, -2]);
        var there = path.Leap(new HamiltonianPath.State(start, [0, 0], Density(start)), step: 1);

        Assert.Equal([0.5, -1], (inverse * there.Position).ToArray());
        Assert.Equal([-0.75, 1.5], there.Momentum.ToArray());
    }

    [Fact]
    public void Next_WhenTheDrawsAreRightBefore_LeavesThemRight()
    {
        // x is normal, y is normal around x^2, z is exponential, and w is Beta(2, 2), so between two limits
        static Evaluation<double> LogDensity(Vector<double> p)
        {
            var (x, y, w) = (p[0], p[1] - p[0] * p[0], p[3]);
            return new Evaluation<double>(
                -x * x / 2 - y * y / 2 - p[2] + Math.Log(w * (1 - w)),
                [-x + 2 * x * y, -y, -1, 1 / w - 1 / (1 - w)]);
        }

        const double none = double.PositiveInfinity;
        var limits = Limits.Checked([0, 0, 1, 0.5], [-none, -none, 0, 0], [none, none, none, 1]);
        var (standard, beta, random) = (Normal.FromVariance(0, 1), new Beta(2, 2), new Random(1));

        // steps of 0.6 are so long that the weights matter, and so short that a path has several halves
        var path = new HamiltonianPath(
            y => limits.EvaluateAt(LogDensity, y), Matrix<double>.Identity(4), stepSize: 0.6, random);

        // each path begins at a draw of its own, so its end is one too. The probability below it is then uniform
        const int paths = 50_000, bins = 20;
        var counts = new int[4][];
        for (var i = 0; i < counts.Length; i++) counts[i] = new int[bins];
        for (var i = 0; i < paths; i++)
        {
            var x = standard.Sample(random);
            var start = limits.ToFree(
                [x, x * x + standard.Sample(random), -Math.Log(1 - random.NextDouble()), beta.Sample(random)]);
            var end = limits.FromFree(path.Next(start, limits.EvaluateAt(LogDensity, start)).Position);

            counts[0][Bin(standard.CumulativeProbability(end[0]))]++;
            counts[1][Bin(standard.CumulativeProbability(end[1] - end[0] * end[0]))]++;
            counts[2][Bin(1 - Math.Exp(-end[2]))]++;
            counts[3][Bin(beta.CumulativeProbability(end[3]))]++;
        }

        static int Bin(double probability) => Math.Min((int)(probability * bins), bins - 1);
        double[] equal = [.. Enumerable.Repeat(paths / (double)bins, bins)];
        Assert.All(counts, c => Assert.True(HypothesisTest.ChiSquaredGoodnessOfFit(c, equal).PValue > 1e-4));
    }

    [Theory]
    [InlineData(0.5, false)]
    [InlineData(10, true)] // one step goes from 1 to about 1 - 10^2 / 2 = -49, with an energy of 49^2 / 2 and more
    public void Next_WhenStepsAreTooLong_Diverges(double stepSize, bool diverges)
    {
        static Evaluation<double> Normal(Vector<double> x) => new(-x[0] * x[0] / 2, -x);
        var path = new HamiltonianPath(Normal, Matrix<double>.Identity(1), stepSize, new Random(1));

        path.Next([1], Normal([1]));

        Assert.Equal(diverges, path.HasDiverged);
        Assert.InRange(path.Acceptance, diverges ? 0 : 0.8, diverges ? 0.5 : 1);
    }

    [Theory]
    [InlineData(0.1, false)]
    [InlineData(0.0001, true)] // 1,023 steps cover a time of 0.1, and the ball turns back after about pi
    public void Next_WhenStepsAreTooShort_IsCutShort(double stepSize, bool isCutShort)
    {
        static Evaluation<double> Normal(Vector<double> x) => new(-x[0] * x[0] / 2, -x);
        var path = new HamiltonianPath(Normal, Matrix<double>.Identity(1), stepSize, new Random(1));

        path.Next([0], Normal([0]));

        Assert.Equal(isCutShort, path.WasCutShort);
    }

    [Fact]
    public void Next_WhenAPathTurnsBackAtItsLastDoubling_IsNotCutShort()
    {
        // 1,023 steps of 0.004 cover a time of 4.1, and the ball turns back after about pi
        var steps = 0;
        var path = new HamiltonianPath(
            x =>
            {
                steps++;
                return new Evaluation<double>(-x.Dot(x) / 2, -x);
            },
            Matrix<double>.Identity(2), stepSize: 0.004, new Random(3));

        path.Next([1, 0], new Evaluation<double>(-0.5, [-1, 0]));

        Assert.Equal((1023, false), (steps, path.WasCutShort));
    }
}
