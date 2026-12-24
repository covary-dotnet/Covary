using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using static Covary.Numerics.Tests.Sampling.CalibrationModels;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Whether the samplers find the unknowns again that simulated data came from. <see cref="Calibration"/> says how.
/// </summary>
/// <remarks>
/// Each test samples hundreds of posteriors, which takes minutes. So they run only where COVARY_RULE_SECONDS is set, as
/// in their own job at night, which finds this class by its name. By hand:
/// <c>COVARY_RULE_SECONDS=1 dotnet test --project tests/Covary.Numerics.Tests --filter-class '*CalibrationRules'</c>.
/// The other tests of this folder notice a mistake in a sampler sooner. This one also sees one in a prior, a likelihood
/// or a distribution, if it moves the posterior by about a fifth of a standard deviation.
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

    private static void AssertCalibrated<TData>(
        Simulation<TData> model, Func<TData, Random, Draws> sample, int dataSets = 1_000)
    {
        SkipByDay();

        // to run a failure again, put the seed from its message here, and keep the number of data sets
        var calibration = Calibration.Run(model, sample, dataSets, seed: Random.Shared.NextInt64());
        TestContext.Current.TestOutputHelper?.WriteLine($"{calibration}");

        // Metropolis on readings had the most refusals, 5 of 5,000, and Nuts on schools 4 of 4,500. So 1 in 100 is
        // about ten times what they need
        calibration.AssertRight(mostRefused: dataSets / 100);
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
