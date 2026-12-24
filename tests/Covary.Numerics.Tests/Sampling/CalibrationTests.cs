using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Tests.Distributions;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// The check itself, on a posterior with a formula. The draws are exact there, so the only mistakes are those that are
/// planted.
/// </summary>
public class CalibrationTests
{
    // the counts of two days, whose rate has the prior Gamma(2, 1). The posterior is Gamma(2 + sum, 1 + 2)
    private static readonly Gamma Prior = new(2, rate: 1);

    private static readonly Simulation<int[]> Days = new(
        "days",
        ["rate"],
        random => [Prior.Sample(random)],
        (p, random) => new Poisson(p[0]).Sample(random, 2),
        (p, counts) => counts.Sum() * Math.Log(p[0]) - 2 * p[0]);

    [Fact]
    public void Run_WhenThePosteriorIsRight_FindsNothing()
    {
        Run(counts => new Gamma(2 + counts.Sum(), rate: 1 + 2)).AssertRight(mostRefused: 0);
    }

    [Fact]
    public void Run_WhenTheJacobianIsForgotten_FindsIt()
    {
        // the density of y = log(rate) is that of the rate times e^y. Without this e^y, the rate has the density of
        // its posterior divided by the rate, so the shape is 1 smaller
        AssertFindsMistake(counts => new Gamma(2 + counts.Sum() - 1, rate: 1 + 2));
    }

    [Fact]
    public void Run_WhenTheDataAreShiftedByOne_FindsIt()
    {
        AssertFindsMistake(counts => new Gamma(2 + counts.Sum(count => count + 1), rate: 1 + 2));
    }

    [Fact]
    public void Run_WhenThePriorIsTwiceAsWide_FindsIt()
    {
        AssertFindsMistake(counts => new Gamma(2 + counts.Sum(), rate: 0.5 + 2));
    }

    [Fact]
    public void Run_WhenTheDataCountTwice_FindsDrawsThatAreTooCloseTogether()
    {
        var calibration = Run(counts => new Gamma(2 + 2 * counts.Sum(), rate: 1 + 2 * 2));

        AssertFails(calibration);
        Assert.Contains(
            calibration.Checks, check => check.PValue < 1e-4 && check.Finding.EndsWith("too close together"));
    }

    [Fact]
    public void Run_WhenTheDataAreIgnored_FindsItOnlyInTheLogLikelihood()
    {
        // the true rate and the draws then both come from the prior, so its rank is uniform
        var calibration = Run(_ => Prior);

        AssertFails(calibration);
        Assert.Equal("log likelihood", calibration.Worst.Quantity);
        Assert.All(calibration.Checks.Where(IsOfTheRate), check => Assert.True(check.PValue > 0.001, $"{check}"));
    }

    [Fact]
    public void Run_WhenADataSetIsRefused_StillRanksItAndCountsIt()
    {
        // a step diverges for every data set without any events
        var calibration = Calibration.Run(
            Days,
            (counts, random) => Exact(new Gamma(2 + counts.Sum(), rate: 1 + 2), random, hasDiverged: counts.Sum() == 0),
            dataSets: 300,
            seed: 1);

        // the sum is 0 with a probability of 1 / (1 + 2)^2, the mean of e^(-2 * rate) over the prior. That is 33 of
        // 300, give or take 5
        Assert.InRange(calibration.Refused, 15, 55);
        calibration.AssertRight(mostRefused: calibration.Refused);

        var error = Assert.ThrowsAny<Exception>(() => calibration.AssertRight(calibration.Refused - 1));
        Assert.Contains($"{calibration.Refused} refused, the first of them data set ", error.Message);
        Assert.Contains("had a step that diverged", error.Message);
    }

    [Fact]
    public void Run_WhenASamplerGivesNoDraws_ThrowsAndNamesTheDataSet()
    {
        var error = Assert.Throws<AggregateException>(() => Calibration.Run(
            Days, (_, _) => throw new CalculationException("The log density is NaN"), dataSets: 1, seed: 7));

        Assert.Contains("days: no draws for data set 1 of seed 7. The log density is NaN", error.Message);
    }

    [Theory]
    [InlineData(50)]
    [InlineData(1_000)]
    public void PValues_WhenRanksAreUniform_AreSmallAsOftenAsTheySay(int ranks)
    {
        var random = new PhiloxRandom(1);
        var pValues = Enumerable.Range(0, 100_000 / ranks)
            .Select(_ => Calibration.PValues([.. Enumerable.Range(0, ranks).Select(_ => random.NextDouble())]))
            .ToArray();

        SamplingAssertions.AssertShareBelowEachLevel([.. pValues.Select(p => p.Middle)]);
        SamplingAssertions.AssertShareBelowEachLevel([.. pValues.Select(p => p.Width)]);
        SamplingAssertions.AssertShareBelowEachLevel([.. pValues.Select(p => p.Shape)]);
    }

    private static Calibration Run(Func<int[], Gamma> posterior) =>
        Calibration.Run(Days, (counts, random) => Exact(posterior(counts), random), dataSets: 300, seed: 1);

    /// <summary>Independent draws, as if from four chains. If one diverged, all its steps did.</summary>
    private static Draws Exact(Gamma posterior, Random random, bool hasDiverged = false) => new(
        [.. Enumerable.Range(0, 4).Select(_ => Matrix<double>.Create(200, 1, (_, _) => posterior.Sample(random)))],
        [.. Enumerable.Range(0, 4).Select(c => Enumerable.Repeat(hasDiverged && c == 0, 200).ToArray())]);

    private static bool IsOfTheRate(Calibration.Check check) => check.Quantity == "rate";

    private static void AssertFindsMistake(Func<int[], Gamma> posterior) => AssertFails(Run(posterior));

    private static void AssertFails(Calibration calibration) =>
        Assert.True(calibration.PValue < Calibration.ChanceOfFalseAlarm, $"{calibration}");
}
