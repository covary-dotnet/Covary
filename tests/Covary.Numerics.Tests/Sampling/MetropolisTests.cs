using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Sampling;

public class MetropolisTests
{
    private const double None = double.NegativeInfinity;

    [Fact]
    public void Sample_WhenAPosteriorHasNoFormula_MatchesAnIntegral()
    {
        // 7 heads in 10 tosses, of a coin that is probably fair, give or take 0.05
        var prior = Normal.FromStandardDeviation(0.5, 0.05);
        double Density(double share) => prior.Density(share) * new Binomial(10, share).Probability(7);

        var draws = Metropolis.Sample(
            p => Math.Log(Density(p[0])), [0.5], [0.1], new Random(1), 10_000, lower: [0], upper: [1]);

        var area = Integral.Between(Density, 0, 1);
        var mean = Integral.Between(share => share * Density(share), 0, 1) / area;
        var favoursHeads = Integral.Between(Density, 0.5, 1) / area;

        // the posterior has a deviation of 0.05, and 10,000 draws of one unknown are worth over 5,000 for these seeds
        // so the standard errors are 0.05 / root(5,000) = 0.0007 and root(0.65 * 0.35 / 5,000) = 0.007. Allow 4
        Assert.Equal(mean, draws.Mean(p => p[0]), 0.003);
        Assert.Equal(favoursHeads, draws.Probability(p => p[0] > 0.5), 0.03);
    }

    [Fact]
    public void Sample_WhenALineGoesThroughYears_MatchesLinearRegression()
    {
        // the slope and the intercept have a correlation of -0.99999, so the steps must learn a very narrow ridge
        double[] years = [.. Enumerable.Range(2001, 20)];
        var noise = Normal.FromStandardDeviation(0, 0.2).Sample(new Random(1), 20);
        double[] degrees = [.. years.Select((year, i) => 9 + 0.03 * (year - 2001) + noise[i])];

        // with a flat prior on the line and 1 / s on the spread, the posterior of the slope is a Student's t, and its
        // 95% interval has the ends of the confidence interval
        double LogDensity(Vector<double> p) =>
            degrees.Select((y, i) => Math.Pow((y - p[0] - p[1] * years[i]) / p[2], 2)).Sum() / -2
            - (years.Length + 1) * Math.Log(p[2]);

        var draws = Metropolis.Sample(LogDensity, [0, 0, 1], [100, 1, 1], new Random(1), 10_000, [None, None, 0]);

        var line = LinearRegression.Fit(years, degrees);
        var interval = line.ConfidenceIntervalForSlope(0, 0.95);
        var tolerance = 0.15 * line.StandardErrorOfSlope(0);
        Assert.Equal(line.Slopes[0], draws.Mean(p => p[1]), tolerance);
        Assert.Equal(interval.Lower, draws.Quantile(p => p[1], 0.025), tolerance);
        Assert.Equal(interval.Upper, draws.Quantile(p => p[1], 0.975), tolerance);
    }

    [Fact]
    public void Sample_WhenTailsAreHeavy_ReachesThem()
    {
        static Draws Cauchy(int seed, int drawsPerChain) => Metropolis.Sample(
            p => -Math.Log(1 + p[0] * p[0]), [0], [1], new Random(seed), drawsPerChain);

        // 0.6% lies more than 100 away. With normal steps alone, most runs of this length never got there
        Assert.All(
            Enumerable.Range(1, 5),
            seed => Assert.Contains(Cauchy(seed, 10_000).Values(p => p[0]), x => Math.Abs(x) > 100));

        // over 40 seeds this has a deviation of 0.5. Allow 2
        Assert.Equal(new StudentT(1).Quantile(0.95), Cauchy(1, 50_000).Quantile(p => p[0], 0.95), 1.0);
    }

    [Fact]
    public void Sample_WhenThereAreOnlyThreeReadings_DrawsTheirWideMean()
    {
        // with a flat prior on the mean and the deviation, the mean is a Student's t with 1 degree of freedom, and its
        // 97.5% point is 26.08
        double[] readings = [19.8, 20.4, 20.9];
        var draws = Metropolis.Sample(
            p => -readings.Sum(x => Math.Pow((x - p[0]) / p[1], 2)) / 2 - 3 * Math.Log(p[1]),
            [20, 1], [1, 0.5], new Random(1), lower: [None, 0]);

        Assert.Equal(0.025, draws.Values(p => p[0]).Count(mean => mean > 26.08) / 200_000.0, 0.01);
    }

    [Fact]
    public void Sample_WhenTheFunctionFailsFarAway_StaysWhereItWorks()
    {
        // the log of a rate, after counts with a mean of 2. Poisson throws for a rate above a billion
        int[] counts = [2, 1, 3, 2, 2];
        var draws = Metropolis.Sample(
            p => counts.Sum(count => new Poisson(Math.Exp(p[0])).LogProbability(count)),
            [0], [1], new Random(1), 10_000);

        // with a flat prior on the log, the rate is Gamma(10, 5)
        Assert.Equal(new Gamma(10, 5).Mean, draws.Mean(p => Math.Exp(p[0])), 0.05);
    }

    [Fact]
    public void Sample_WhenTwoUnknownsDependOnEachOther_KeepsThemTogether()
    {
        // five readings of a thermometer, where neither the temperature nor the size of the errors is known
        double[] readings = [20.3, 19.8, 20.6, 20.1, 20.7];
        double LogDensity(Vector<double> p) =>
            readings.Sum(Normal.FromStandardDeviation(p[0], p[1]).LogDensity) - Math.Log(p[1]);

        var draws = Metropolis.Sample(LogDensity, [20, 1], [1, 1], new Random(1), 10_000, lower: [None, 0]);

        // from SciPy, an integral over the variance: 0.0493. If the two were independent it would be 0.0252
        var both = draws.Probability(p => p[0] > 20.5 && p[1] > 0.6);
        Assert.Equal(0.0493, both, 0.01);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(8)]
    public void Sample_WhenEachUnknownStepsOnFromTheLast_MatchesTheMomentsOfTheWalk(int unknowns)
    {
        // each is 1 above the one before, give or take 1. So p[i] has a mean and a variance of i + 1
        static double LogDensity(Vector<double> p) =>
            -Enumerable.Range(0, p.Length).Sum(i => Math.Pow(p[i] - (i == 0 ? 0 : p[i - 1]) - 1, 2)) / 2;

        var draws = Metropolis.Sample(
            LogDensity, new double[unknowns], [.. Enumerable.Repeat(1.0, unknowns)], new Random(1), 10_000);

        // over 30 seeds the means were at most 0.11 deviations off, and the deviations 5%
        for (var i = 0; i < unknowns; i++)
        {
            var (values, deviation) = (draws.Values(p => p[i]), Math.Sqrt(i + 1));
            Assert.Equal(i + 1, values.Average(), 0.12 * deviation);
            Assert.Equal(deviation, values.SampleStandardDeviation(), 0.07 * deviation);
        }
    }

    [Fact]
    public void Sample_WhenSevenUnknownsAreIndependent_HasNoBiasInTheFirst()
    {
        // seven standard normals. With steps from new Random(seed), the mean of the first is about -0.04
        var draws = Metropolis.Sample(
            p => -p.Dot(p) / 2, new double[7], [1, 1, 1, 1, 1, 1, 1], new Random(1), 120_000);

        // over 40 seeds this has a deviation of 0.008. Allow nearly 4
        Assert.Equal(0, draws.Values(p => p[0]).Average(), 0.03);
    }

    [Fact]
    public void Sample_WhenEightSchoolsShareTwoUnknowns_MatchesAnIntegral()
    {
        // what coaching did for the marks in eight schools, with the standard error of each (Rubin, 1981)
        // p holds the mean of all schools, their spread, and how many spreads each school is from the mean
        double[] effects = [28, 8, -3, 7, -1, 1, 18, 12];
        double[] errors = [15, 10, 16, 11, 9, 11, 10, 18];
        double Effect(Vector<double> p, int school) => p[0] + p[1] * p[school + 2];
        double LogDensity(Vector<double> p) => Enumerable.Range(0, 8).Sum(
            i => Math.Pow(p[i + 2], 2) + Math.Pow((effects[i] - Effect(p, i)) / errors[i], 2)) / -2;

        var draws = Metropolis.Sample(
            LogDensity,
            [8, 10, 0, 0, 0, 0, 0, 0, 0, 0],
            [10, 5, 1, 1, 1, 1, 1, 1, 1, 1],
            new Random(1),
            15_000,
            lower: [None, 0, None, None, None, None, None, None, None, None]);

        // from SciPy: all but the spread can be integrated by hand. The deviation of the first effect is 8.4
        Assert.Equal(11.40, draws.Mean(p => Effect(p, 0)), 0.8);
        Assert.Equal(0.681, draws.Probability(p => Effect(p, 0) > Effect(p, 2)), 0.04);
    }

    [Theory]
    [InlineData(0, double.PositiveInfinity, 1)]  // e^-x above 0
    [InlineData(double.NegativeInfinity, 0, -1)] // e^x below 0
    public void Sample_WhenAnUnknownHasOneLimit_StaysOnItsSide(double lower, double upper, double mean)
    {
        var draws = Metropolis.Sample(
            p => -Math.Abs(p[0]), [mean], [1], new Random(1), 5_000, lower: [lower], upper: [upper]);

        Assert.All(draws.Values(p => p[0]), x => Assert.InRange(x, lower, upper));
        Assert.Equal(mean, draws.Mean(p => p[0]), 0.1);
        Assert.Equal(1, draws.StandardDeviation(p => p[0]), 0.1);
    }

    [Theory]
    [InlineData(0, double.MaxValue, 1)]
    [InlineData(-double.MaxValue, 0, -1)]
    public void Sample_WhenTheSecondLimitIsVeryFarAway_StillReachesTheFirst(double lower, double upper, double mean)
    {
        // e^-|x| on one side of 0. A share of 1 - e^-0.1 = 0.095 lies within 0.1 of it
        var draws = Metropolis.Sample(
            p => -Math.Abs(p[0]), [mean], [1], new Random(1), 5_000, lower: [lower], upper: [upper]);

        Assert.Equal(mean, draws.Mean(p => p[0]), 0.1);
        Assert.Equal(0.095, draws.Probability(p => Math.Abs(p[0]) < 0.1), 0.03);
    }

    [Theory]
    [InlineData(0, double.PositiveInfinity, 0.798, 0.603)] // root(2 / pi) and root(1 - 2 / pi)
    [InlineData(-0.5, 2, 0.446, 0.614)]
    [InlineData(-1.9e12, 1.9e12, 0, 1)]
    [InlineData(-1.9e12, double.PositiveInfinity, 0, 1)]
    public void Sample_WhenLimitsCutANormal_MatchesTheMomentsOfWhatIsLeft(
        double lower, double upper, double mean, double deviation)
    {
        // from the formulas of a truncated normal: the mean is (f(lower) - f(upper)) / (F(upper) - F(lower))
        var draws = Metropolis.Sample(
            p => -p[0] * p[0] / 2, [0.5], [1], new Random(1), 10_000, lower: [lower], upper: [upper]);

        Assert.Equal(mean, draws.Mean(p => p[0]), 0.04);
        Assert.Equal(deviation, draws.StandardDeviation(p => p[0]), 0.04);
    }

    [Theory]
    [InlineData(-1e16, 1e16)]
    [InlineData(-1e16, double.PositiveInfinity)]
    [InlineData(-double.MaxValue, double.MaxValue)]
    public void Sample_WhenEveryLimitIsTooFarForTheSpread_Throws(double lower, double upper)
    {
        // near 0 the draws would be steps of 2 or more apart, for a normal with a deviation of 1
        var error = Assert.Throws<ArgumentException>(
            "initialSpread",
            () => Metropolis.Sample(p => -p[0] * p[0] / 2, [0], [1], new Random(1), lower: [lower], upper: [upper]));

        Assert.Contains("infinity for none", error.Message);
    }

    [Fact]
    public void Sample_WhenAnUnknownHasTwoLimits_IsUniformBetweenThem()
    {
        // evenly from 2 to 5. The variance is 3^2 / 12
        var draws = Metropolis.Sample(_ => 0, [3], [1], new Random(1), 5_000, lower: [2], upper: [5]);

        Assert.Equal(3.5, draws.Mean(p => p[0]), 0.05);
        Assert.Equal(Math.Sqrt(0.75), draws.StandardDeviation(p => p[0]), 0.03);
    }

    [Fact]
    public void Sample_WhenALimitLiesBetweenTwoUnknowns_TakesMinusInfinity()
    {
        // evenly over the triangle 0 < a < b < 1, a has a mean of 1/3 and b of 2/3
        var draws = Metropolis.Sample(
            p => p[0] < p[1] ? 0 : None, [0.3, 0.7], [0.2, 0.2], new Random(1), 5_000, lower: [0, 0], upper: [1, 1]);

        Assert.Equal(1 / 3.0, draws.Mean(p => p[0]), 0.03);
        Assert.Equal(2 / 3.0, draws.Mean(p => p[1]), 0.03);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Sample_WhenUnitsChange_ChangesOnlyTheUnits(double unit)
    {
        double[] Draw(double size) => Metropolis
            .Sample(
                p => -Math.Pow(p[0] / size, 2) / 2,
                [2 * size], [3 * size], new Random(1), 500, warmUpPerChain: 1_000)
            .Values(p => p[0] / size);

        var expected = Draw(1);
        var actual = Draw(unit);

        for (var i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-9);
    }

    [Fact]
    public void Sample_WhenTheSeedIsTheSame_GivesTheSameDraws()
    {
        double[] Draw(int seed) =>
            Metropolis.Sample(p => -p[0] * p[0], [0], [1], new Random(seed), 100).Values(p => p[0]);

        Assert.Equal(Draw(1), Draw(1));
        Assert.NotEqual(Draw(1), Draw(2));
    }

    [Fact]
    public void Sample_WhenTheCallerBringsAnotherGenerator_DependsOnItAlone()
    {
        double[] Draw(Random random) =>
            Metropolis.Sample(p => -p[0] * p[0], [0], [1], random, 100).Values(p => p[0]);

        Assert.Equal(Draw(new PhiloxRandom(1)), Draw(new PhiloxRandom(1)));
        Assert.NotEqual(Draw(new PhiloxRandom(1)), Draw(new PhiloxRandom(1, stream: 1)));

        // a second call goes on where the first stopped
        var shared = new Random(1);
        Assert.NotEqual(Draw(shared), Draw(shared));
    }

    [Fact]
    public void Sample_WhenTheWarmUpIsLonger_TakesThatManyMoreStepsInEachChain()
    {
        int CallsWith(int warmUpPerChain)
        {
            var calls = 0;
            Metropolis.Sample(
                p =>
                {
                    calls++;
                    return -p[0] * p[0] / 2;
                },
                [0], [1], new Random(1), 100, warmUpPerChain: warmUpPerChain);
            return calls;
        }

        Assert.Equal(4 * 200, CallsWith(300) - CallsWith(100));
    }

    [Fact]
    public void Sample_WhenThereAreFourChains_NoneFollowsAnother()
    {
        var draws = Metropolis.Sample(p => -p[0] * p[0] / 2, [0], [1], new Random(1), 2_000);

        // a chain is worth some 400 independent draws, so chance gives a correlation of about 1 / root(400) = 0.05
        var chains = draws.Values(p => p[0]).Chunk(2_000).ToArray();
        for (var c = 1; c < chains.Length; c++)
            for (var other = 0; other < c; other++)
                Assert.InRange(chains[c].Correlation(chains[other]), -0.25, 0.25);
    }

    [Fact]
    public void Sample_WhenTheFunctionChangesItsVector_GivesTheSameDraws()
    {
        double Reads(Vector<double> p) => -p[0] * p[0];
        double Writes(Vector<double> p)
        {
            var value = Reads(p);
            p[0] = 1000;
            return value;
        }

        double[] Draw(Func<Vector<double>, double> f) =>
            Metropolis.Sample(f, [0], [1], new Random(1), 100).Values(p => p[0]);

        Assert.Equal(Draw(Reads), Draw(Writes));
    }

    [Fact]
    public void Sample_WhenDrawsCrowdAgainstALimit_NeverAsksOnIt()
    {
        // so much of this density lies close to 1 that 1 + e^y often rounds to 1
        var asked = new List<double>();
        Metropolis.Sample(
            p =>
            {
                asked.Add(p[0]);
                return -0.95 * Math.Log(p[0] - 1) - p[0];
            },
            [2], [1], new Random(1), 2_000, lower: [1]);

        Assert.All(asked, x => Assert.True(x > 1 && double.IsFinite(x)));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Sample_WhenTheLogDensityIsNotANumber_ThrowsAndNamesThePoint(double value)
    {
        // it must not count as minus infinity, because the part above 1 would then be missing without a word
        var error = Assert.Throws<CalculationException>(() => Metropolis.Sample(
            p => p[0] > 1 ? value : -p[0] * p[0], [0], [1], new Random(1), 1_000));

        Assert.Matches(@"at p = \[[1-9]", error.Message);
    }

    [Fact]
    public void Sample_WhenALimitIsForgotten_SaysToGiveIt()
    {
        // 1 is one reading, and p[0] its standard deviation. Below 0 the logarithm is NaN, and nothing throws
        var error = Assert.Throws<CalculationException>(() => Metropolis.Sample(
            p => -Math.Log(p[0]) - 1 / (2 * p[0] * p[0]) - p[0], [1], [1], new Random(1), 1_000));

        Assert.Contains("NaN at p = [-", error.Message);
        Assert.Contains("a lower limit of 0", error.Message);
    }

    [Fact]
    public void Sample_WhenTheLogDensityThrows_NamesThePointAndKeepsTheCause()
    {
        // without a limit, the chain tries a standard deviation below 0
        var error = Assert.Throws<CalculationException>(() => Metropolis.Sample(
            p => Normal.FromStandardDeviation(0, p[0]).LogDensity(1), [1], [1], new Random(1), 1_000));

        Assert.Contains("failed at p = [-", error.Message);
        Assert.IsType<ArgumentOutOfRangeException>(error.InnerException);
    }

    [Fact]
    public void Sample_WhenEveryStartIsImpossible_Throws()
    {
        var error = Assert.Throws<CalculationException>(
            () => Metropolis.Sample(_ => None, [0], [1], new Random(1)));

        Assert.Contains("around initial", error.Message);
    }

    [Theory]
    [InlineData(0.0, 1.0, 0.0, 1.0)]        // on its lower limit
    [InlineData(2.0, 1.0, 0.0, 1.0)]        // above its upper limit
    [InlineData(double.NaN, 1.0, 0.0, 1.0)]
    [InlineData(0.5, 0.0, 0.0, 1.0)]        // sure of a guess, so all chains would start together
    [InlineData(0.5, 1.0, double.NaN, 1.0)]
    [InlineData(0.5, 1.0, 1.0, 0.0)]        // the limits the wrong way round
    public void Sample_WhenAnArgumentIsNotValid_Throws(double initial, double initialSpread, double lower, double upper)
    {
        Assert.Throws<ArgumentException>(
            () => Metropolis.Sample(_ => 0, [initial], [initialSpread], new Random(1), 100, [lower], [upper]));
    }

    [Fact]
    public void Sample_WhenListsHaveDifferentLengths_Throws()
    {
        var random = new Random(1);

        Assert.Throws<ArgumentException>(() => Metropolis.Sample(_ => 0, [], [], random));
        Assert.Throws<ArgumentException>(() => Metropolis.Sample(_ => 0, [1, 2], [1], random));
        Assert.Throws<ArgumentException>(() => Metropolis.Sample(_ => 0, [1, 2], [1, 1], random, lower: [0]));
        Assert.Throws<ArgumentException>(() => Metropolis.Sample(_ => 0, [1, 2], [1, 1], random, upper: [3]));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => Metropolis.Sample(_ => 0, [1], [1], random, drawsPerChain: 99));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => Metropolis.Sample(_ => 0, [1], [1], random, warmUpPerChain: 99));
    }
}
