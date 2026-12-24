using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using static Covary.Numerics.Tests.Sampling.CalibrationModels;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Whether the samplers find the unknowns again that simulated data came from. <see cref="Calibration"/> says how.
/// </summary>
/// <remarks>
/// Each test samples some hundred posteriors, which takes minutes. So they run only where COVARY_RULE_SECONDS is set,
/// as at night, which finds this class by the end of its name. By hand:
/// <c>COVARY_RULE_SECONDS=1 dotnet test --project tests/Covary.Numerics.Tests --filter-class '*CalibrationRules'</c>.
/// The other tests of this folder notice a mistake in a sampler sooner. This one also sees one in a prior, a likelihood
/// or a distribution, and what happens on data that nobody chose.
/// </remarks>
public class CalibrationRules
{
    // ----- right models, with a new seed each time -----

    [Fact]
    public void Nuts_OnReadings_IsCalibrated() => AssertCalibrated(
        Readings.Simulation,
        (readings, random) => Readings.SampleWithNuts(p => Readings.LogPosterior(p, readings), random));

    [Fact]
    public void Nuts_OnCounts_IsCalibrated() => AssertCalibrated(
        Counts.Simulation,
        (counts, random) => Counts.SampleWithNuts(p => Counts.LogPosterior(p, counts), random));

    [Fact]
    public void Nuts_OnPatients_IsCalibrated() => AssertCalibrated(
        Patients.Simulation,
        (gotBetter, random) => Patients.SampleWithNuts(p => Patients.LogPosterior(p, gotBetter), random));

    [Fact]
    public void Nuts_OnSchools_IsCalibrated() => AssertCalibrated(
        Schools.Simulation,
        (effects, random) => Schools.SampleWithNuts(p => Schools.LogPosterior(p, effects), random),
        dataSets: 500); // each takes as long as three of the others

    [Fact]
    public void Metropolis_OnReadings_IsCalibrated() => AssertCalibrated(
        Readings.Simulation,
        (readings, random) => Readings.SampleWithMetropolis(p => Readings.LogPosterior(p, readings), random));

    [Fact]
    public void Metropolis_OnCounts_IsCalibrated() => AssertCalibrated(
        Counts.Simulation,
        (counts, random) => Counts.SampleWithMetropolis(p => Counts.LogPosterior(p, counts), random));

    // ----- mistakes in a model, with the same seed each time -----

    [Fact]
    public void Nuts_WhenAJacobianIsForgotten_IsNotCalibrated() => AssertFindsMistake(
        Readings.Simulation,
        // as if the unknown were y = log(spread), without the e^y that its density then needs. For eight readings that
        // moves the spread by only a quarter of its standard deviation
        (readings, random) => Readings.SampleWithNuts(
            p => Readings.LogPosterior(p, readings) - Variable.Log(p[1]), random),
        dataSets: 1_000);

    [Fact]
    public void Nuts_WhenTheDataAreShiftedByOne_IsNotCalibrated() => AssertFindsMistake(
        Patients.Simulation,
        // each patient gets the outcome of the next
        (gotBetter, random) => Patients.SampleWithNuts(
            p => Patients.LogPosterior(p, Vector<double>.From([.. gotBetter[1..], gotBetter[0]])), random),
        dataSets: 100);

    [Fact]
    public void Nuts_WhenTheDataAreIgnored_IsNotCalibrated() => AssertFindsMistake(
        Readings.Simulation,
        (_, random) => Readings.SampleWithNuts(Readings.LogPrior, random),
        dataSets: 100);

    [Fact]
    public void Nuts_WhenAPriorIsTwiceAsWide_IsNotCalibrated() => AssertFindsMistake(
        Schools.Simulation,
        // the prior of the spread falls as e^(-0.2 * spread), and here as e^(-0.1 * spread)
        (effects, random) => Schools.SampleWithNuts(p => Schools.LogPosterior(p, effects) + 0.1 * p[1], random),
        dataSets: 300);

    private static void AssertCalibrated<TData>(
        Simulation<TData> model, Func<TData, Random, Draws> sample, int dataSets = 1_000)
    {
        SkipByDay();
        var calibration = Calibration.Run(model, sample, dataSets, seed: Random.Shared.NextInt64());

        // 7 of 18,000 data sets were refused, so 10 of one model are far more than chance
        TestContext.Current.TestOutputHelper?.WriteLine($"{calibration}");
        calibration.AssertRight(mostRefused: 10);
    }

    private static void AssertFindsMistake<TData>(
        Simulation<TData> model, Func<TData, Random, Draws> sample, int dataSets)
    {
        SkipByDay();
        var calibration = Calibration.Run(model, sample, dataSets, seed: 1);

        TestContext.Current.TestOutputHelper?.WriteLine($"{calibration}");
        Assert.True(calibration.PValue < Calibration.ChanceOfFalseAlarm, $"The mistake was not found. {calibration}");
    }

    private static void SkipByDay() => Assert.SkipUnless(
        Environment.GetEnvironmentVariable("COVARY_RULE_SECONDS") is { Length: > 0 },
        "This takes minutes, so it runs at night, or with COVARY_RULE_SECONDS set");
}
