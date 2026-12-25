using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>Metropolis and Nuts on the same plain densities, and both sides of what the two accept.</summary>
public class SamplerLimitsTests
{
    private const double None = double.NegativeInfinity;

    private delegate Draws Sampler(
        Func<Vector<double>, Evaluation<double>> logDensity,
        double[]? initial,
        double[]? spread,
        int draws = 100,
        int warmUp = 100,
        double[]? lower = null,
        double[]? upper = null);

    private static readonly (string Name, Sampler Sample)[] Samplers =
    [
        ("Metropolis", (logDensity, initial, spread, draws, warmUp, lower, upper) => Metropolis.Sample(
            p => logDensity(p).Value, initial, spread, new Random(1), lower, upper, draws, warmUp)),
        ("Nuts", (logDensity, initial, spread, draws, warmUp, lower, upper) => Nuts.Sample(
            logDensity, initial, spread, new Random(1), lower, upper, draws, warmUp))
    ];

    [Fact]
    public void Sample_ForPlainDensitiesInAnyUnits_MatchesTheirMoments()
    {
        // the log density of t and its slope. e^(-t - e^-t) leans to the right, with Euler's constant as its mean, and
        // t^3 * e^-t above 0 is Gamma(4, 1)
        (string Name, Func<double, double> F, Func<double, double> Slope, double Lower, double Mean, double Variance)[]
            densities =
            [
                ("normal", t => -t * t / 2, t => -t, None, 0, 1),
                ("Gumbel", t => -t - Math.Exp(-t), t => Math.Exp(-t) - 1, None, 0.5772, Math.PI * Math.PI / 6),
                ("gamma", t => 3 * Math.Log(t) - t, t => 3 / t - 1, 0, 4, 4)
            ];

        foreach (var (name, sample) in Samplers)
            foreach (var (density, f, slope, lower, mean, variance) in densities)
                foreach (var (unit, shift) in Units.Zip([0, 1e6, -1e6]))
                {
                    var draws = sample(
                        p =>
                        {
                            var t = p[0] / unit - shift;
                            return new(f(t), [slope(t) / unit]);
                        },
                        [(shift + 1) * unit], [unit], draws: 1_500, warmUp: 500, lower: [(shift + lower) * unit]);

                    // 6,000 draws are worth over 600 here, so a mean has a standard error of 1/25 deviation, and a
                    // deviation one of 1/25 of itself, as these tails are a little heavier than a normal's. Allow 5
                    var deviation = Math.Sqrt(variance);
                    var meanIsOff = draws.Values(p => p[0] / unit - shift).Average() / deviation - mean / deviation;
                    var spreadIsOff = draws.Values(p => p[0] / unit).SampleStandardDeviation() / deviation - 1;
                    Assert.True(
                        Math.Abs(meanIsOff) <= 0.2 && Math.Abs(spreadIsOff) <= 0.2,
                        $"{name}, {density} in units of {unit}, moved by {shift}: {meanIsOff}, {spreadIsOff}");
                }
    }

    [Fact]
    public void Sample_WhenEveryUnknownHasItsOwnUnit_MatchesTheMomentsOfEach()
    {
        // three normals with deviations of 1e-6, 1 and 1e6, and means of 1e6 deviations
        foreach (var (_, sample) in Samplers)
        {
            var draws = sample(
                p =>
                {
                    var z = Vector<double>.Create(3, i => p[i] / Units[i] - 1e6);
                    return new(-z.Dot(z) / 2, Vector<double>.Create(3, i => -z[i] / Units[i]));
                },
                [.. Units.Select(unit => 1e6 * unit)], [.. Units.Select(unit => 5 * unit)], 2_500, 1_000);

            // 10,000 draws are worth over 500 here, so the standard errors are at most 0.045. Allow 5
            for (var i = 0; i < 3; i++)
            {
                Assert.Equal(0, draws.Mean(p => p[i] / Units[i] - 1e6), 0.22);
                Assert.Equal(1, draws.Values(p => p[i] / Units[i]).SampleStandardDeviation(), 0.22);
            }
        }
    }

    [Fact]
    public void Sample_WhenTheStartIsNotInsideItsLimitsOrHasNoSpread_Throws()
    {
        foreach (var (_, sample) in Samplers)
            foreach (var unit in Units)
            {
                // e^(-x / unit) from 1 to 2 units
                Draws From(double initial, double spread) => sample(
                    p => new(-p[0] / unit, [-1 / unit]),
                    [initial * unit], [spread * unit], lower: [unit], upper: [2 * unit]);

                foreach (var (initial, spread) in new[] { (1.000001, 1), (1.5, 0.01), (1.999999, 1) })
                    Assert.Equal(400, From(initial, spread).Values(p => p[0]).Length);

                foreach (var initial in new[] { 1, 2, 0.999999, 2.000001, -1.5, double.NaN, None, -None })
                    Assert.Throws<ArgumentException>("initial", () => From(initial, 1));

                foreach (var spread in new[] { 0, -1e-6, -1, double.NaN, -None })
                {
                    Assert.Throws<ArgumentException>("initialSpread", () => From(1.5, spread));
                    Assert.Throws<ArgumentException>("initialSpread", () => sample(Normal, [0], [spread * unit]));
                }
            }
    }

    [Fact]
    public void Sample_WhenALimitIsTooFarForTheSpread_Throws()
    {
        // the spread must be at least 5e-13 of the distance to the nearest limit
        foreach (var (_, sample) in Samplers)
            foreach (var unit in Units)
            {
                Draws WithLimit(double distance) => sample(
                    p => new(-Math.Pow(p[0] / unit, 2) / 2, [-p[0] / unit / unit]),
                    [0], [unit], lower: [-distance * unit], upper: [1e13 * unit]);

                Assert.Equal(400, WithLimit(1.9e12).Values(p => p[0]).Length);
                Assert.Throws<ArgumentException>("initialSpread", () => WithLimit(2.1e12));
            }
    }

    [Fact]
    public void Sample_WhenListsOrCountsDoNotFit_NamesTheArgument()
    {
        foreach (var (_, sample) in Samplers)
        {
            var fits = sample(Normal, [0, 0], [1, 1], lower: [None, -9], upper: [9, 9]);
            Assert.Equal(400, fits.Values(p => p[1]).Length);

            foreach (var count in new[] { 99, 1, 0, -100, int.MinValue })
            {
                Assert.Throws<ArgumentOutOfRangeException>("drawsPerChain", () => sample(Normal, [0], [1], count));
                Assert.Throws<ArgumentOutOfRangeException>(
                    "warmUpPerChain", () => sample(Normal, [0], [1], warmUp: count));
            }

            Assert.Throws<ArgumentException>("initial", () => sample(Normal, [], []));
            Assert.Throws<ArgumentException>("initial", () => sample(Normal, null, [1]));
            foreach (var list in new double[][] { [], [1], [1, 1, 1] })
            {
                Assert.Throws<ArgumentException>("initialSpread", () => sample(Normal, [0, 0], list));
                Assert.Throws<ArgumentException>("lower", () => sample(Normal, [2, 2], [1, 1], lower: list));
                Assert.Throws<ArgumentException>("upper", () => sample(Normal, [0, 0], [1, 1], upper: list));
            }
        }

        Assert.Throws<ArgumentNullException>("logDensity", () => Metropolis.Sample(null!, [0], [1], new Random(1)));
        Assert.Throws<ArgumentNullException>("random", () => Metropolis.Sample(_ => 0, [0], [1], null!));
        Assert.Throws<ArgumentNullException>("logDensity", () => Nuts.Sample(null!, [0], [1], new Random(1)));
        Assert.Throws<ArgumentNullException>("random", () => Nuts.Sample(Normal, [0], [1], null!));
    }

    [Fact]
    public void Sample_WhenStartsAreImpossible_TriesOneHundred()
    {
        foreach (var (_, sample) in Samplers)
        {
            Draws After(int impossible)
            {
                var calls = 0;
                return sample(p => ++calls <= impossible ? new(None, [0]) : Normal(p), [0], [1]);
            }

            Assert.Equal(400, After(99).Values(p => p[0]).Length);
            var error = Assert.Throws<CalculationException>(() => After(100));
            Assert.Contains("minus infinity at 100 points around initial", error.Message);
        }
    }

    [Fact]
    public void Sample_WhenTheDensityIsZeroNearTheStart_NeedsAFewPossibleOnes()
    {
        foreach (var (_, sample) in Samplers)
            foreach (var (unit, shift) in Units.Zip([0, 1e6, -1e6]))
            {
                // a normal without the part below an edge. Half of the starts are above 0, and 1 in 1e23 above 10
                Draws Above(double edge) => sample(
                    p =>
                    {
                        var z = p[0] / unit - shift;
                        return z > edge ? new(-z * z / 2, [-z / unit]) : new(None, [double.NaN]);
                    },
                    [shift * unit], [unit]);

                Assert.All(Above(0).Values(p => p[0] / unit - shift), z => Assert.True(z > 0));
                Assert.Throws<CalculationException>(() => Above(10));
            }
    }

    [Fact]
    public void Sample_WhenTheLogDensityFails_ThrowsOnlyWhereADrawCouldBe()
    {
        Func<double>[] failures =
        [
            () => double.NaN,
            () => double.PositiveInfinity,
            () => throw new ArgumentException("no such value"),
            () => throw new CalculationException("no answer")
        ];

        foreach (var (_, sample) in Samplers)
            foreach (var unit in Units)
                foreach (var failure in failures)
                {
                    // a normal that fails beyond some deviations. A share of 2% is beyond 2, and no draw beyond 100
                    Draws FailsBeyond(double deviations) => sample(
                        p =>
                        {
                            var z = p[0] / unit;
                            return z > deviations ? new(failure(), [1]) : new(-z * z / 2, [-z / unit]);
                        },
                        [0], [unit], 300, 300);

                    Assert.Equal(1_200, FailsBeyond(100).Values(p => p[0]).Length);
                    var error = Assert.Throws<CalculationException>(() => FailsBeyond(2));
                    Assert.Contains(" at p = [", error.Message);
                }
    }

    [Fact]
    public void Mean_WhenTheDensityRisesForEver_Throws()
    {
        // e^x and e^(x^2 / 2) have no area, and the chains only climb
        foreach (var (_, sample) in Samplers)
            foreach (var unit in Units)
            {
                var straight = sample(p => new(p[0] / unit, [1 / unit]), [0], [unit]);
                var steeper = sample(p => new(Math.Pow(p[0] / unit, 2) / 2, [p[0] / unit / unit]), [0], [unit]);

                Assert.Throws<CalculationException>(() => straight.Mean(p => p[0]));
                Assert.Throws<CalculationException>(() => steeper.Mean(p => p[0]));
            }
    }

    private static Evaluation<double> Normal(Vector<double> p) => new(-p.Dot(p) / 2, -p);
}
