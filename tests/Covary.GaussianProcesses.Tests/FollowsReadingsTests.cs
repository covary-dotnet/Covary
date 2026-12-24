using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests;

public class FollowsReadingsTests
{
    // readings 100 length scales apart say nothing about each other, so with as much noise as variance the curve goes
    // half of the way to each. A reading of 2 leaves 1, which is one deviation of the noise
    private static readonly GaussianProcess HalfOfTheWay = new(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 1);

    [Theory]
    [InlineData(1, true)]
    [InlineData(4, true)]
    [InlineData(5, false)]
    public void FollowsReadings_WhenTheSignChangesAfterEachRun_MatchesHandWorking(int run, bool expected)
    {
        double[] x = [.. Enumerable.Range(0, 20).Select(i => 100.0 * i)];
        double[] y = [.. Enumerable.Range(0, 20).Select(i => i / run % 2 == 0 ? 2.0 : -2)];

        // a reading beside a change has one neighbour of each sign, which is 0 on average. The others match theirs
        // runs of 5 change 3 times, so 20 - 6 = 14 match, and 14 / 20 = 0.7 is above the limit, 3 / root(20) = 0.67
        // runs of 4 change 4 times, which gives 12 / 20 = 0.6. Runs of 1 give -1
        // the band allows 1/2 for each reading, so 10, which is less than 14 and 12
        Assert.Equal(expected, HalfOfTheWay.Fit(x, y).FollowsReadings);
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void FollowsReadings_WhenThePatternIsWithinTheBand_IsTrue(double size, bool expected)
    {
        double[] x = [.. Enumerable.Range(0, 20).Select(i => 100.0 * i)];
        double[] y = [.. x.Select((_, i) => i < 10 ? size : -size)];

        // 18 of 20 match, each with (size / 2)^2, which makes 4.5 or 18. The band allows 1/2 for each reading, so 10
        Assert.Equal(expected, HalfOfTheWay.Fit(x, y).FollowsReadings);
    }

    [Fact]
    public void FollowsReadings_WhenReadingsComeInAnotherOrder_IsTheSame()
    {
        // the runs of 5 from above, with the readings beside a change first. A reading has two nearest ones, and taking
        // the first of them would give (20 - 12) / 20 = 0.4
        int[] besideAChange = [4, 5, 9, 10, 14, 15];
        int[] order = [.. besideAChange, .. Enumerable.Range(0, 20).Except(besideAChange)];
        double[] x = [.. order.Select(i => 100.0 * i)];
        double[] y = [.. order.Select(i => i / 5 % 2 == 0 ? 2.0 : -2)];

        Assert.False(HalfOfTheWay.Fit(x, y).FollowsReadings);
    }

    [Theory]
    [InlineData(2, false)]
    [InlineData(-2, true)]
    public void FollowsReadings_WhenEachPlaceIsMeasuredTwice_ComparesTheTwo(double second, bool expected)
    {
        // the curve goes 2/3 of the way to the average of the two. If they agree, it could have gone closer, and each
        // leaves 2/3 on the same side. If they differ, it is right to pass between them
        double[] x = [.. Enumerable.Range(0, 20).Select(i => 100.0 * (i / 2))];
        double[] y = [.. Enumerable.Range(0, 20).Select(i => (i / 2 % 2 == 0 ? 1 : -1) * (i % 2 == 0 ? 2 : second))];

        Assert.Equal(expected, HalfOfTheWay.Fit(x, y).FollowsReadings);
    }

    [Fact]
    public void FollowsReadings_WhenTwoReadingsAreUnsure_GoesByTheOthers()
    {
        // 20 good readings in two halves, and two poor ones that disagree by far more than the others are large
        double[] x = [.. Enumerable.Range(0, 22).Select(i => 100.0 * i)];
        double[] y = [.. x.Select((_, i) => i < 10 ? 2.0 : -2)];
        double[] errors = [.. x.Select(_ => 1.0)];
        (y[20], y[21]) = (100, -100);
        (errors[20], errors[21]) = (1000, 1000);

        Assert.False(new GaussianProcess(new Rbf(1, 1), 0).Fit(x, y, errors).FollowsReadings);
    }

    [Fact]
    public void FollowsReadings_WhenThereAreFewReadings_CannotTell()
    {
        // 6 of 8 match their neighbours, but 3 / root(8) is above 1
        double[] x = [.. Enumerable.Range(0, 8).Select(i => 100.0 * i)];

        Assert.True(HalfOfTheWay.Fit(x, [2, 2, 2, 2, -2, -2, -2, -2]).FollowsReadings);
        Assert.True(HalfOfTheWay.Fit([0], [2]).FollowsReadings);
    }

    [Theory]
    [InlineData(48, true)]
    [InlineData(50, false)]
    public void FollowsReadings_WhenThereAreManyReadings_AllowsATenth(int runsOfFour, bool expected)
    {
        // runs of 4 and then runs of 2, each with the other sign. Two in each run of 4 match both neighbours, and so do
        // the first and the last reading, with their only one. That is 98 or 102 of 1000. 3 / root(1000) is only 0.095
        double[] signs = [.. Enumerable.Range(0, 1000)
            .Select(i => i < 4 * runsOfFour ? i / 4 : runsOfFour + (i - 4 * runsOfFour) / 2)
            .Select(run => run % 2 == 0 ? 1.0 : -1)];
        double[] x = [.. Enumerable.Range(0, 1000).Select(i => 100.0 * i)];

        // with so small a variance the curve stays at 0, and its band allows almost nothing
        var flat = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1e-6), noiseVariance: 1);

        Assert.Equal(expected, flat.Fit(x, signs).FollowsReadings);
    }

    [Fact]
    public void FollowsReadings_WhenReadingsAreExact_IsTrue()
    {
        // the curve goes a little less far than each wave. That is a pattern, but far smaller than the band
        double[] x = [.. Enumerable.Range(0, 100).Select(i => i / 10.0)];
        double[] y = [.. x.Select(Math.Sin)];

        Assert.True(new GaussianProcess(new Rbf(1.5, 1), noiseVariance: 1e-4).Fit(x, y).FollowsReadings);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void FollowsReadings_WhenTheLengthScaleIsTooLongForTheWaves_IsFalseInAnyUnits(double unit)
    {
        double[] x = [.. Enumerable.Range(0, 100).Select(i => i / 5.0)];
        var y = Noisy([.. x.Select(Math.Sin)], new Random(1));

        // the same curve in other units, and far from 0
        double[] scaledX = [.. x.Select(at => unit * (1e6 + at))];
        double[] scaledY = [.. y.Select(value => unit * (1e6 + value))];
        bool Follows(double lengthScale) =>
            new GaussianProcess(
                    new Rbf(unit * lengthScale, unit * unit), 0.09 * unit * unit, new ConstantMean(unit * 1e6))
                .Fit(scaledX, scaledY).FollowsReadings;

        Assert.True(Follows(lengthScale: 1));
        Assert.False(Follows(lengthScale: 10));
    }

    [Fact]
    public void FollowsReadings_WithInputsInDifferentUnits_FindsTheNearestInBoth()
    {
        // a wave in the first input, from 0 to 1. Without dividing by the spread, the second alone would decide which
        // readings are near, as it goes to 1000
        var random = new Random(1);
        var x = Matrix<double>.FromColumns(
            [.. Enumerable.Range(0, 200).Select(_ => random.NextDouble())],
            [.. Enumerable.Range(0, 200).Select(_ => 1000 * random.NextDouble())]);
        var y = Noisy([.. Enumerable.Range(0, 200).Select(i => Math.Sin(10 * x[i, 0]))], random);

        Assert.True(new GaussianProcess(new Rbf([0.2, 1000], 1), 0.09).Fit(x, y).FollowsReadings);
        Assert.False(new GaussianProcess(new Rbf([100, 1000], 1), 0.09).Fit(x, y).FollowsReadings);
    }

    [Fact]
    public void FollowsReadings_WhenRoundingMakesOneNeighborSeemNearer_CountsBoth()
    {
        // the runs of 5 from above on a grid of 0.1, where 0.6 - 0.5 is a little more than 0.5 - 0.4. Taking only the
        // nearer one would give 10 / 20, which is below the limit
        double[] x = [.. Enumerable.Range(0, 20).Select(i => 0.1 * i)];
        double[] y = [.. Enumerable.Range(0, 20).Select(i => i / 5 % 2 == 0 ? 2.0 : -2)];

        Assert.False(new GaussianProcess(new Rbf(lengthScale: 0.001, variance: 1), 1).Fit(x, y).FollowsReadings);
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(10, false)]
    public void FollowsReadings_WithOneInput_IsTheSameAsWithSeveral(double lengthScale, bool expected)
    {
        // an even grid, random places, and places that are measured several times
        var random = new Random(1);
        double[][] layouts =
        [
            [.. Enumerable.Range(0, 60).Select(i => 0.7 * i)],
            [.. Enumerable.Range(0, 60).Select(_ => 42 * random.NextDouble())],
            [.. Enumerable.Range(0, 60).Select(_ => 2.1 * random.Next(20))]
        ];
        var kernel = new Rbf(lengthScale, variance: 1);

        foreach (var x in layouts)
        {
            var y = Noisy([.. x.Select(Math.Sin)], random);

            // a second input that repeats the first makes every distance root(2) times as long, so the nearest
            // observations stay the same
            var repeated = Matrix<double>.FromColumns(x, x);

            Assert.Equal(expected, new GaussianProcess(kernel, 0.09).Fit(x, y).FollowsReadings);
            Assert.Equal(expected, new GaussianProcess(kernel.On(0), 0.09).Fit(repeated, y).FollowsReadings);
        }
    }

    [Fact]
    public void Train_WhenItConvergesToAFlatLine_DoesNotFollowTheReadings()
    {
        double[] x = [.. Enumerable.Range(0, 60).Select(i => i / 6.0)];
        var y = Noisy([.. x.Select(at => Math.Sin(4 * at))], new Random(1));
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 200));

        var flat = trainer.Train(x, y, new GaussianProcess(new Rbf(lengthScale: 20, variance: 1), 1));
        var waves = trainer.Train(x, y, new GaussianProcess(new Rbf(lengthScale: 0.5, variance: 1), 0.1));

        Assert.True(flat.Converged);
        Assert.False(flat.FollowsReadings);
        Assert.True(waves.FollowsReadings);
    }

    /// <summary>The values with a scatter of 0.3 added.</summary>
    private static double[] Noisy(double[] values, Random random) =>
        [.. values.Select(value => Normal.FromStandardDeviation(value, 0.3).Sample(random))];
}
