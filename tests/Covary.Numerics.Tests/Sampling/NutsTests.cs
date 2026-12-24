using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Sampling;

public class NutsTests
{
    private const double None = double.NegativeInfinity;

    // what coaching did for the marks in eight schools, with the standard error of each (Rubin, 1981)
    private static readonly double[] Effects = [28, 8, -3, 7, -1, 1, 18, 12];
    private static readonly double[] Errors = [15, 10, 16, 11, 9, 11, 10, 18];
    private static readonly double[] SpreadAboveZero = [None, 0, None, None, None, None, None, None, None, None];

    [Fact]
    public void Sample_WhenAPosteriorHasNoFormula_MatchesAnIntegral()
    {
        // 7 heads in 10 tosses, of a coin that is probably fair, give or take 0.05
        var prior = Normal.FromStandardDeviation(0.5, 0.05);
        double Density(double share) => prior.Density(share) * new Binomial(10, share).Probability(7);

        Variable LogDensity(VariableVector p)
        {
            var z = (p[0] - 0.5) / 0.05;
            return 7 * Variable.Log(p[0]) + 3 * Variable.Log(1 - p[0]) - z * z / 2;
        }

        var draws = Nuts.Sample(
            WithGradient(LogDensity), [0.5], [0.1], new Random(1), 2_000, lower: [0], upper: [1]);

        var area = Integral.Between(Density, 0, 1);
        var mean = Integral.Between(share => share * Density(share), 0, 1) / area;
        var favoursHeads = Integral.Between(Density, 0.5, 1) / area;

        // the posterior has a deviation of 0.05, and 8,000 draws are worth over 2,500 here. So the standard errors are
        // 0.05 / root(2,500) = 0.001 and root(0.65 * 0.35 / 2,500) = 0.01. Allow 4
        Assert.Equal(mean, draws.Mean(p => p[0]), 0.004);
        Assert.Equal(favoursHeads, draws.Probability(p => p[0] > 0.5), 0.04);
    }

    [Fact]
    public void Sample_WhenDrawsCrowdAgainstALimit_MatchesTheExponential()
    {
        // the rate after 0 events in 1,000 hours, with a flat prior. Its density is e^(-1000 * rate) above 0
        var draws = Nuts.Sample(
            WithGradient(p => -1000 * p[0]), [0.01], [0.01], new Random(1), lower: [0]);

        // 16,000 draws are worth over 2,000 here, so a share of 0.05 has a standard error of 0.005. Allow 3
        var rate = new Exponential(1000);
        Assert.Equal(0.05, draws.Probability(p => p[0] < rate.Quantile(0.05)), 0.015);
        Assert.Equal(0.05, draws.Probability(p => p[0] > rate.Quantile(0.95)), 0.015);
        Assert.Equal(0.001, draws.Mean(p => p[0]), 0.0001);
    }

    [Fact]
    public void Sample_WhenAnUnknownHasAnUpperLimit_StaysBelowIt()
    {
        // e^x below 0 has a mean of -1 and a deviation of 1
        var draws = Nuts.Sample(WithGradient(p => p[0]), [-1], [1], new Random(1), upper: [0]);

        Assert.All(draws.Values(p => p[0]), x => Assert.True(x < 0));
        Assert.Equal(0, draws.PathsCutShort);
        Assert.Equal(-1, draws.Mean(p => p[0]), 0.1);
        Assert.Equal(1, draws.StandardDeviation(p => p[0]), 0.1);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(8)]
    public void Sample_WhenEachUnknownStepsOnFromTheLast_MatchesTheMomentsOfTheWalk(int unknowns)
    {
        // each is 1 above the one before, give or take 1. So p[i] has a mean and a variance of i + 1
        var logDensity = WithGradient(p =>
        {
            var value = -Variable.Pow(p[0] - 1, 2) / 2;
            for (var i = 1; i < unknowns; i++) value -= Variable.Pow(p[i] - p[i - 1] - 1, 2) / 2;
            return value;
        });

        var draws = Nuts.Sample(
            logDensity, new double[unknowns], [.. Enumerable.Repeat(1.0, unknowns)], new Random(1), 1_000);

        // over 30 seeds the means were at most 0.08 deviations off, and the deviations 5%
        for (var i = 0; i < unknowns; i++)
        {
            var (values, deviation) = (draws.Values(p => p[i]), Math.Sqrt(i + 1));
            Assert.Equal(i + 1, values.Average(), 0.1 * deviation);
            Assert.Equal(deviation, values.SampleStandardDeviation(), 0.07 * deviation);
        }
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
        var draws = Nuts.Sample(
            WithGradient(p => -p[0] * p[0] / 2), [0.5], [1], new Random(1), 2_000, lower: [lower], upper: [upper]);

        Assert.Equal(mean, draws.Mean(p => p[0]), 0.07);
        Assert.Equal(deviation, draws.StandardDeviation(p => p[0]), 0.05);
    }

    [Fact]
    public void Sample_WhenALineGoesThroughYears_MatchesLinearRegression()
    {
        // the slope and the intercept have a correlation of -0.99999, so the warm-up must learn a very narrow ridge
        double[] years = [.. Enumerable.Range(2001, 20)];
        var noise = Normal.FromStandardDeviation(0, 0.2).Sample(new Random(1), 20);
        double[] degrees = [.. years.Select((year, i) => 9 + 0.03 * (year - 2001) + noise[i])];
        var (x, y) = (Vector<double>.From(years), Vector<double>.From(degrees));

        // with a flat prior on the line and 1 / s on the spread, the posterior of the slope is a Student's t, and its
        // 95% interval has the ends of the confidence interval
        var draws = Nuts.Sample(
            WithGradient(p =>
            {
                var errors = (y - (p[0] + p[1] * x)) / p[2];
                return -errors.Dot(errors) / 2 - (years.Length + 1) * Variable.Log(p[2]);
            }),
            [0, 0, 1], [100, 1, 1], new Random(1), 2_000, lower: [None, None, 0]);

        var line = LinearRegression.Fit(years, degrees);
        var interval = line.ConfidenceIntervalForSlope(0, 0.95);
        var tolerance = 0.15 * line.StandardErrorOfSlope(0);
        Assert.Equal(line.Slopes[0], draws.Mean(p => p[1]), tolerance);
        Assert.Equal(interval.Lower, draws.Quantile(p => p[1], 0.025), tolerance);
        Assert.Equal(interval.Upper, draws.Quantile(p => p[1], 0.975), tolerance);
    }

    [Fact]
    public void Sample_WhenTailsAreHeavy_MatchesTheCauchyDistribution()
    {
        var draws = Nuts.Sample(WithGradient(p => -Variable.Log(1 + p[0] * p[0])), [0], [1], new Random(1));

        // over 40 seeds this has a deviation of 0.7. Allow 2
        Assert.Equal(new StudentT(1).Quantile(0.95), draws.Quantile(p => p[0], 0.95), 1.4);

        // from 1,000 away the density hardly pulls back, so a path is still on its way after 1,023 steps
        Assert.InRange(draws.PathsCutShort, 1, 100);
        Assert.Contains($"{draws.PathsCutShort} of 16000 paths were cut short after 1023 steps", draws.ToString());
    }

    [Fact]
    public void Sample_WhenThereAreOnlyThreeReadings_RefusesTheEndsOfTheirWideMean()
    {
        // with a flat prior on the mean and the deviation, the mean has the tails of a Cauchy distribution
        Vector<double> readings = [19.8, 20.4, 20.9];
        var draws = Nuts.Sample(
            WithGradient(p =>
            {
                var errors = (readings - p[0]) / p[1];
                return -errors.Dot(errors) / 2 - 3 * Variable.Log(p[1]);
            }),
            [20, 1], [1, 0.5], new Random(1), 2_000, lower: [None, 0], targetAcceptance: 0.99);

        var error = Assert.Throws<CalculationException>(() => draws.Quantile(p => p[0], 0.975));
        Assert.Contains("has not settled", error.Message);
    }

    [Fact]
    public void Sample_WhenEightSchoolsAreScaledByTheirSpread_MatchesAnIntegral()
    {
        // p holds the mean of all schools, their spread, and how many spreads each school is from the mean
        var draws = Nuts.Sample(
            WithGradient(p =>
            {
                var (mean, spread, z) = (p[0], p[1], p[2..]);
                var misses = (Vector<double>.From(Effects) - (mean + spread * z)).PointwiseMultiply(
                    Vector<double>.From([.. Errors.Select(error => 1 / error)]));
                return -(z.Dot(z) + misses.Dot(misses)) / 2;
            }),
            [8, 10, 0, 0, 0, 0, 0, 0, 0, 0],
            [10, 5, 1, 1, 1, 1, 1, 1, 1, 1],
            new Random(1),
            2_000,
            lower: SpreadAboveZero,
            targetAcceptance: 0.99);

        // from SciPy: all but the spread can be integrated by hand. The deviation of the first effect is 8.4
        double Effect(Vector<double> p, int school) => p[0] + p[1] * p[school + 2];
        Assert.Equal(11.40, draws.Mean(p => Effect(p, 0)), 0.8);
        Assert.Equal(0.681, draws.Probability(p => Effect(p, 0) > Effect(p, 2)), 0.04);
    }

    [Fact]
    public void Sample_WhenEightSchoolsAreNotScaled_RefusesToAnswer()
    {
        // the same model with the effects themselves. As the spread comes close to 0, all have to be close to the mean,
        // and no step is short enough. The effective draws alone would let a wrong answer pass
        var draws = Nuts.Sample(
            p =>
            {
                var (mean, spread) = (p[0], p[1]);
                var value = -8 * Math.Log(spread);
                Vector<double> gradient = [0, -8 / spread, 0, 0, 0, 0, 0, 0, 0, 0];
                for (var i = 0; i < 8; i++)
                {
                    var (a, b) = ((p[i + 2] - mean) / spread, (Effects[i] - p[i + 2]) / Errors[i]);
                    value -= (a * a + b * b) / 2;
                    gradient[0] += a / spread;
                    gradient[1] += a * a / spread;
                    gradient[i + 2] = b / Errors[i] - a / spread;
                }

                return new Evaluation<double>(value, gradient);
            },
            [8, 10, .. Effects],
            [10, 5, .. Errors],
            new Random(1),
            lower: SpreadAboveZero);

        var error = Assert.Throws<CalculationException>(() => draws.Mean(p => p[0]));
        Assert.Contains("diverged. Among them p[1] is most unusual: near", error.Message);
        Assert.Throws<CalculationException>(() => draws.Quantile(p => p[0], 0.5));
        Assert.Throws<CalculationException>(() => draws.Probability(p => p[0] > 0));
        Assert.Contains("diverged. Among them p[1] is most unusual: near", draws.ToString());
        Assert.Equal(16_000, draws.Values(p => p[0]).Length);
    }

    [Fact]
    public void Sample_WhenAStepDiverges_RefusesUntilTheCallerAsksForShorterSteps()
    {
        // a normal cut off at 0. The log of x is what moves, and its density falls very sharply above a deviation
        Draws HalfNormal(double targetAcceptance) => Nuts.Sample(
            WithGradient(p => -p[0] * p[0] / 2),
            [1], [1], new Random(1), lower: [0], targetAcceptance: targetAcceptance);

        var error = Assert.Throws<CalculationException>(() => HalfNormal(0.8).Mean(p => p[0]));
        Assert.Contains("Try a higher targetAcceptance, such as 0.99", error.Message);
        Assert.Contains("give it a lower or an upper limit", error.Message);

        // the mean is root(2 / pi)
        Assert.Equal(0.798, HalfNormal(0.99).Mean(p => p[0]), 0.05);
    }

    [Fact]
    public void Sample_WhenTheTargetAcceptanceIsCloserToOne_TakesShorterSteps()
    {
        int CallsWith(double targetAcceptance)
        {
            var calls = 0;
            Nuts.Sample(
                p =>
                {
                    calls++;
                    return new Evaluation<double>(-p[0] * p[0] / 2, -p);
                },
                [1], [1], new Random(1), lower: [0], targetAcceptance: targetAcceptance);
            return calls;
        }

        // over 40 seeds 0.999 took 1.46 times as many calls. If the warm-up did not reach so high, it would be 1.1
        Assert.True(CallsWith(0.999) > 1.25 * CallsWith(0.99));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Sample_WhenTheTargetAcceptanceIsNotInsideZeroToOne_Throws(double targetAcceptance)
    {
        Assert.Throws<ArgumentOutOfRangeException>("targetAcceptance", () => Nuts.Sample(
            Normal2, [0, 0], [1, 1], new Random(1), targetAcceptance: targetAcceptance));
    }

    [Fact]
    public void Sample_WhenTheBestStepChangesOnTheWay_KeepsItsStepAndCountsWhereItStays()
    {
        // x is standard normal, and y is normal with the deviation e^x. Steps diverge where x is small, so look at the
        // values themselves
        var x = Nuts.Sample(
            WithGradient(p => -p[0] * p[0] / 2 - Variable.Pow(p[1] * Variable.Exp(-p[0]), 2) / 2 - p[0]),
            [0, 0], [1, 1], new Random(1), targetAcceptance: 0.8).Values(p => p[0]);

        // the normal has 0.159 below -1. For 20 seeds this was 0.103 to 0.226, and 0.052 to 0.094 for a chain whose
        // step goes on changing by as much after the warm-up. Shorter steps would hide the difference
        Assert.InRange(x.Count(value => value < -1) / (double)x.Length, 0.1, 0.24);

        // where a chain stays, the same draw counts again. Leaving it out would favour the places that are easy to
        // leave
        Assert.Contains(x.Zip(x.Skip(1)), pair => pair.First == pair.Second);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Sample_WhenUnitsChange_ChangesOnlyTheUnits(double unit)
    {
        double[] Draw(double size) => Nuts
            .Sample(WithGradient(p => -Variable.Pow(p[0] / size, 2) / 2), [2 * size], [3 * size], new Random(1), 100)
            .Values(p => p[0] / size);

        var expected = Draw(1);
        var actual = Draw(unit);

        // rounding grows along a path, so a few digits fewer than for Metropolis
        for (var i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-6);
    }

    [Fact]
    public void Sample_WhenTheSeedIsTheSame_GivesTheSameDraws()
    {
        double[] Draw(int seed) => Nuts.Sample(Normal2, [0, 0], [1, 1], new Random(seed), 100).Values(p => p[0]);

        Assert.Equal(Draw(1), Draw(1));
        Assert.NotEqual(Draw(1), Draw(2));
    }

    [Fact]
    public void Sample_WhenTheWarmUpIsLonger_CallsTheFunctionMore()
    {
        int CallsWith(int warmUpPerChain)
        {
            var calls = 0;
            Nuts.Sample(
                p =>
                {
                    calls++;
                    return Normal2(p);
                },
                [0, 0], [1, 1], new Random(1), 100, warmUpPerChain: warmUpPerChain);
            return calls;
        }

        // each draw takes a few calls, and there are 200 draws in a chain or 1,100
        Assert.InRange(CallsWith(1_000) / (double)CallsWith(100), 3, 8);
    }

    [Fact]
    public void Sample_WhenThereAreFourChains_NoneFollowsAnother()
    {
        var draws = Nuts.Sample(Normal2, [0, 0], [1, 1], new Random(1), 1_000);

        // a chain is worth some 400 independent draws or more, so chance gives a correlation of about 0.05
        var chains = draws.Values(p => p[0]).Chunk(1_000).ToArray();
        for (var c = 1; c < chains.Length; c++)
            for (var other = 0; other < c; other++)
                Assert.InRange(chains[c].Correlation(chains[other]), -0.25, 0.25);
    }

    [Fact]
    public void Sample_WhenTheFunctionReusesItsVectors_GivesTheSameDraws()
    {
        var gradient = new Vector<double>(2);
        Evaluation<double> Reuses(Vector<double> p)
        {
            var value = -p.Dot(p) / 2;
            (gradient[0], gradient[1]) = (-p[0], -p[1]);
            (p[0], p[1]) = (1000, 1000);
            return new Evaluation<double>(value, gradient);
        }

        double[] Draw(Func<Vector<double>, Evaluation<double>> f) =>
            Nuts.Sample(f, [0, 0], [1, 1], new Random(1), 100).Values(p => p[1]);

        Assert.Equal(Draw(Normal2), Draw(Reuses));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1.7e9)] // a time in seconds
    public void Sample_WhenTheCentreIsFarFromZero_AcceptsTheSameGradient(double centre)
    {
        // a Student's t with 3 degrees of freedom. A normal would not do, as its gradient is a straight line, and an
        // estimate from two points is exact however far apart they are
        var draws = Nuts.Sample(
            WithGradient(p => -2 * Variable.Log(1 + (p[0] - centre) * (p[0] - centre) / 3)),
            [centre], [1], new Random(1), 1_000);

        Assert.Equal(centre, draws.Quantile(p => p[0], 0.5), 0.2);
    }

    [Fact]
    public void Sample_WhenAPeriodIsAddedToATimeInSeconds_AcceptsItsGradient()
    {
        // something that comes back every day, 1 second early or late. Next to 1.7e9 a tiny change of the period is
        // rounded away
        static Evaluation<double> LogDensity(Vector<double> p)
        {
            double value = 0, byTime = 0, byPeriod = 0;
            for (var day = -10; day <= 10; day++)
            {
                var error = 1.7e9 + 86400.0 * day + Math.Sin(day) - (p[0] + day * p[1]);
                value -= error * error / 2;
                byTime += error;
                byPeriod += day * error;
            }

            return new(value, [byTime, byPeriod]);
        }

        for (var seed = 1; seed <= 5; seed++)
        {
            var draws = Nuts.Sample(LogDensity, [1.7e9, 86400], [1, 0.01], new Random(seed), 100);
            Assert.Equal(400, draws.Values(p => p[1]).Length);
        }
    }

    // ----- errors ------

    [Fact]
    public void Sample_WhenTheFunctionOnlyFailsFarAway_IgnoresItInTheWarmUp()
    {
        // counts that grow. The first steps can go to a rate above a million, which Poisson does not take
        int[] counts = [0, 1, 0, 2, 1];
        var failures = 0;
        var draws = Nuts.Sample(
            p =>
            {
                var value = -p.Dot(p) / 50;
                var gradient = p * (-1 / 25.0);
                for (var i = 0; i < counts.Length; i++)
                {
                    var rate = Math.Exp(p[0] + p[1] * i);
                    if (rate > 1e6) failures++;
                    value += new Poisson(rate).LogProbability(counts[i]);
                    gradient[0] += counts[i] - rate;
                    gradient[1] += (counts[i] - rate) * i;
                }

                return new Evaluation<double>(value, gradient);
            },
            [0, 0], [1, 1], new Random(1), 1_000);

        Assert.NotEqual(0, failures);
        Assert.InRange(draws.EffectiveDraws(p => p[0]), 400, 8_000);
    }

    [Fact]
    public void Sample_WhenALimitIsForgotten_NamesThePointAndSaysToGiveIt()
    {
        // 1 is one reading, and p[0] its standard deviation. Below 0 the logarithm is NaN
        var error = Assert.Throws<CalculationException>(() => Nuts.Sample(
            WithGradient(p => -Variable.Log(p[0]) - 1 / (2 * p[0] * p[0]) - p[0]), [1], [1], new Random(1)));

        Assert.Contains("NaN at p = [-", error.Message);
        Assert.Contains("a lower limit of 0", error.Message);
    }

    [Fact]
    public void Sample_WhenAPartOfTheGradientIsNotANumber_ThrowsAndNamesIt()
    {
        // no path would pass 1, and the draws beyond it would be missing without a word
        var error = Assert.Throws<CalculationException>(() => Nuts.Sample(
            p => new Evaluation<double>(-p.Dot(p) / 2, [-p[0], p[1] > 1 ? double.NaN : -p[1]]),
            [0, 0], [0.1, 0.1], new Random(1)));

        Assert.Contains("The gradient by p[1] is NaN at p = [", error.Message);
    }

    [Fact]
    public void Sample_WhenAGradientByHandIsWrong_ThrowsAndNamesIt()
    {
        var error = Assert.Throws<CalculationException>(() => Nuts.Sample(
            p => new Evaluation<double>(-p.Dot(p) / 2, [-p[0], p[1]]), [0, 0], [1, 1], new Random(1)));

        Assert.StartsWith("The gradient by p[1] is ", error.Message);
        Assert.Contains("but the values nearby say", error.Message);
    }

    [Fact]
    public void Sample_ForEveryCentreWidthAndSpread_TakesTheRightGradientAndNoOther()
    {
        // the chains start within a few widths of the centre, or nearly all far out in the tails. Doubles near 1.7e12
        // are 2.4e-4 apart, so hardly any fit into a width of 1e-3
        var peaks =
            from centre in new[] { 0, 1.7e9, 1.7e12 }
            from width in new[] { 1e-3, 1, 1e3 }
            from spreadInWidths in new[] { 1, 10, 1000 }
            where centre < 1.7e12 || width > 1e-3
            select (centre, width, spreadInWidths);

        Assert.All(peaks, peak =>
        {
            var (centre, width, spreadInWidths) = peak;
            bool TakesTimes(double factor, int seed) =>
                Takes(StudentT(centre, width, factor), centre, spreadInWidths * width, seed);

            // an error of 1% is allowed, for rounding
            Assert.True(TakesTimes(1, seed: 1), "The right gradient was refused");
            Assert.True(TakesTimes(1.005, seed: 1), "1.005 times the gradient was refused");

            // where a check takes a wrong one by chance, it is from about one start in ten, so try 20 of them
            foreach (var factor in new[] { 0.97, 1.03, -1, 0 })
            {
                for (var seed = 1; seed <= 20; seed++)
                {
                    Assert.False(TakesTimes(factor, seed), $"{factor} times the gradient was taken, with seed {seed}");
                }
            }
        });
    }

    [Fact]
    public void Sample_WhenAConstantIsAddedToTheLogDensity_AllowsForItsRoundingAndNoMore()
    {
        // doubles near 1e10 are 2e-6 apart, which can hide the small change of a value close to the peak. Near 1e5 they
        // are 1.5e-11 apart, which hides no error of 3%
        for (var seed = 1; seed <= 20; seed++)
        {
            Assert.True(Takes(StudentT(constant: -1e10), 0, 1, seed), $"Refused the right gradient with seed {seed}");
            Assert.False(
                Takes(StudentT(factor: 1.03, constant: -1e5), 0, 1, seed), $"Took a wrong gradient with seed {seed}");
        }
    }

    [Theory]
    [InlineData(1.7e12, 1, 0)] // a time in milliseconds, with a limit that is as far away as may be
    [InlineData(1.7e9, 1e-3, 0)]
    [InlineData(0, 1, -1e5)] // a log density of many readings
    public void Sample_WhenRoundingIsLarge_StillTellsARightGradientFromAWrongOne(
        double centre, double width, double constant)
    {
        Draws Draw(double factor) => Nuts.Sample(
            StudentT(centre, width, factor, constant),
            [centre], [width], new Random(1), 100, lower: [centre == 0 ? None : 0]);

        Assert.Equal(400, Draw(1).Values(p => p[0]).Length);
        Assert.Throws<CalculationException>(() => Draw(-1));
    }

    [Theory]
    [InlineData(0.97)]
    [InlineData(1.03)]
    [InlineData(-1)]
    public void Sample_WhenTheSpreadIsFarWiderThanThePeak_StillRefusesAWrongGradient(double factor)
    {
        // two points on the two sides of the peak can fit a wrong gradient by chance
        for (var seed = 1; seed <= 200; seed++)
        {
            Assert.Throws<CalculationException>(() => Nuts.Sample(
                StudentT(factor: factor), [0], [seed % 2 == 0 ? 10 : 1000], new Random(seed), 100));
        }
    }

    [Fact]
    public void Sample_WhenAnArgumentIsNotValid_Throws()
    {
        var random = new Random(1);

        Assert.Throws<ArgumentException>(() => Nuts.Sample(Normal2, [], [], random));
        Assert.Throws<ArgumentException>(() => Nuts.Sample(Normal2, [0, 0], [1], random));
        Assert.Throws<ArgumentException>(() => Nuts.Sample(Normal2, [0, 0], [1, 1], random, lower: [1, 1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => Nuts.Sample(Normal2, [0, 0], [1, 1], random, 99));
        Assert.Throws<ArgumentOutOfRangeException>(
            "warmUpPerChain", () => Nuts.Sample(Normal2, [0, 0], [1, 1], random, warmUpPerChain: 99));
        Assert.Throws<ArgumentException>(
            "logDensity", () => Nuts.Sample(p => new Evaluation<double>(0, [0]), [0, 0], [1, 1], random));
    }

    private static Evaluation<double> Normal2(Vector<double> p) => new(-p.Dot(p) / 2, -p);

    /// <summary>
    /// The log density of a Student's t with 3 degrees of freedom, plus a constant. Its derivative is
    /// -4z / (3 + z^2) / width, and any factor but 1 makes that wrong.
    /// </summary>
    private static Func<Vector<double>, Evaluation<double>> StudentT(
        double centre = 0, double width = 1, double factor = 1, double constant = 0) => p =>
    {
        var z = (p[0] - centre) / width;
        return new(constant - 2 * Math.Log(1 + z * z / 3), [factor * -4 * z / (3 + z * z) / width]);
    };

    /// <summary>Whether Nuts samples with this gradient, and does not refuse it.</summary>
    private static bool Takes(
        Func<Vector<double>, Evaluation<double>> logDensity, double initial, double spread, int seed)
    {
        try
        {
            Nuts.Sample(logDensity, [initial], [spread], new Random(seed), 100, warmUpPerChain: 100);
            return true;
        }
        catch (CalculationException error) when (error.Message.StartsWith("The gradient by "))
        {
            return false;
        }
    }

    private static Func<Vector<double>, Evaluation<double>> WithGradient(Func<VariableVector, Variable> logDensity) =>
        p => Gradient.ByReverseMode(logDensity, p);
}
