using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class PoissonRegressionTests
{
    // the last step moves the line by less than 1e-5, and leaves about the square of that
    // the standard errors belong to the line before that step, so they have about 5 digits
    private const double Tolerance = 1e-8;
    private const int Samples = 1_000;

    [Fact]
    public void Fit_WhenGivenTwoGroups_FindsTheirMeansAndTheRatio()
    {
        // the curve has a free value for each group, so it gives their means, 4 and 16. The slope is log(16 / 4)
        var fit = TwoGroups();

        Assert.Equal(4, fit.Predict(0), Tolerance);
        Assert.Equal(16, fit.Predict(1), Tolerance);
        Assert.Equal(Math.Log(4), fit.Intercept, Tolerance);
        Assert.Equal(Math.Log(4), fit.Slopes[0], Tolerance);
    }

    [Fact]
    public void AsQuasiPoisson_WhenCountsVaryTwiceAsMuch_GivesRootTwoTimesTheErrors()
    {
        // (2 - 4)^2 / 4 + (6 - 4)^2 / 4 + (12 - 16)^2 / 16 + (20 - 16)^2 / 16 = 4, with 4 - 2 degrees of freedom
        var fit = TwoGroups();

        Assert.Equal(2, fit.Dispersion, Tolerance);

        // the log of a ratio of two Poisson totals, 8 and 32, has variance 1/8 + 1/32
        var quasi = fit.AsQuasiPoisson();
        Assert.Equal(Math.Sqrt(1.0 / 8 + 1.0 / 32), fit.StandardErrorOfSlope(0), 1e-5);
        Assert.Equal(Math.Sqrt(2 * (1.0 / 8 + 1.0 / 32)), quasi.StandardErrorOfSlope(0), 1e-5);

        // the fit itself does not change, and the curve is the same
        Assert.False(fit.IsQuasiPoisson);
        Assert.True(quasi.IsQuasiPoisson);
        Assert.Equal(fit.Dispersion, quasi.Dispersion);
        Assert.Equal(fit.Slopes[0], quasi.Slopes[0]);
        Assert.Equal(fit.Predict(1), quasi.Predict(1));
    }

    [Fact]
    public void Results_WhenOneNumberGoesIn_AgreeWithManyDigits()
    {
        // expected values from Newton's method with 40 digits, in mpmath
        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 6, 3, 4, 12, 7, 20]);

        Assert.Equal(0.11766776092917, fit.Intercept, Tolerance);
        Assert.Equal(0.33898446699258, fit.Slopes[0], Tolerance);
        Assert.Equal(1.4429362094034, fit.Dispersion, Tolerance);
        Assert.Equal(23.772464660563, fit.Predict(9), 1e-6);

        // as a Poisson, with a normal distribution
        Assert.Equal(0.06969639139851, fit.StandardErrorOfSlope(0), 1e-6);
        AssertInterval(0.2023820499991, 0.4755868839861, fit.ConfidenceIntervalForSlope(0, 0.95), 1e-5);
        AssertInterval(14.75059114036, 38.31236800345, fit.ConfidenceIntervalAt(9, 0.95), 1e-3);
        AssertTest(4.863730534545, 1.151937146e-6, Normal.Standard, fit.TestSlope(0));

        // with the dispersion, and Student's t for 8 points less 2
        var quasi = fit.AsQuasiPoisson();
        Assert.Equal(0.0837208942563, quasi.StandardErrorOfSlope(0), 1e-6);
        AssertInterval(0.134126818648, 0.543842115337, quasi.ConfidenceIntervalForSlope(0, 0.95), 1e-5);
        AssertInterval(11.6210880886, 48.6297041833, quasi.ConfidenceIntervalAt(9, 0.95), 1e-3);
        AssertTest(4.04898287344, 0.00673387433155, new StudentT(6), quasi.TestSlope(0));
    }

    [Fact]
    public void AsQuasiPoisson_WhenCountsVaryLessThanAPoisson_GivesSmallerErrors()
    {
        // expected values from mpmath, as above
        var x = Matrix<double>.From(
            [[0, 0.5], [1, -0.2], [0, 1.1], [1, 0.3], [0, -0.7], [1, 1.5], [0, 0.1], [1, -1]]);

        var fit = PoissonRegression.Fit(x, [1, 3, 4, 2, 0, 9, 2, 1]);

        Assert.Equal(0.15667410953694, fit.Intercept, Tolerance);
        AssertClose([0.66899813280936, 0.92787317275857], fit.Slopes, Tolerance);
        Assert.Equal(3.6313657919052, fit.Predict([1, 0.5]), Tolerance);
        Assert.Equal(0.51649894534376, fit.Dispersion, Tolerance);
        Assert.Equal(0.465411146222, fit.StandardErrorOfSlope(0), 1e-5);
        AssertInterval(2.090218312206, 6.308823072507, fit.ConfidenceIntervalAt([1, 0.5], 0.95), 1e-4);

        var quasi = fit.AsQuasiPoisson();
        Assert.Equal(0.3344810359278, quasi.StandardErrorOfSlope(0), 1e-5);
        AssertInterval(2.157573230763, 6.111874826123, quasi.ConfidenceIntervalAt([1, 0.5], 0.95), 1e-4);
    }

    [Fact]
    public void ConfidenceIntervalAt_WhenAllCountsAreEqual_IsNotCertain()
    {
        // 15 events in all have a Poisson standard deviation of root(15), so the log of the mean has 1 / root(15)
        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5], [3, 3, 3, 3, 3]);

        var margin = 1.959963984540054 / Math.Sqrt(15);
        AssertInterval(3 * Math.Exp(-margin), 3 * Math.Exp(margin), fit.ConfidenceIntervalAt(3, 0.95), 1e-12);
    }

    [Fact]
    public void AsQuasiPoisson_WhenTheCurvePassesThroughEveryCount_Throws()
    {
        // the counts double at each step, so nothing is left to estimate the dispersion from
        var fit = PoissonRegression.Fit([0, 1, 2, 3], [100_000_000, 200_000_000, 400_000_000, 800_000_000]);

        Assert.Equal(Math.Log(2), fit.Slopes[0], Tolerance);
        Assert.Throws<CalculationException>(fit.AsQuasiPoisson);
        Assert.Throws<CalculationException>(PoissonRegression.Fit([1, 2, 3], [3, 3, 3]).AsQuasiPoisson);
    }

    [Fact]
    public void Fit_WhenTwoTownsHaveOneRate_AddsUpTheirCasesAndTheirPeople()
    {
        // 3 cases among 1,000 people and 7 among 4,000, in thousands: 10 cases among 5, so the rate is 2
        var fit = PoissonRegression.Fit(new Matrix<double>(2, 0), [3, 7], exposures: [1, 4]);

        Assert.Equal(2, fit.Predict([]), Tolerance);

        // the towns expect 2 and 8, so the dispersion is ((3 - 2)^2 / 2 + (7 - 8)^2 / 8) / (2 - 1)
        Assert.Equal(0.625, fit.Dispersion, Tolerance);

        // the log of a Poisson total of 10 has a variance of 1/10
        var margin = 1.959963984540054 * Math.Sqrt(0.1);
        Assert.Equal(2 * Math.Exp(-margin), fit.ConfidenceIntervalAt([], 0.95).Lower, 1e-5);
    }

    [Fact]
    public void Fit_WhenGivenShipsThatServedForDifferentTimes_AgreesWithR()
    {
        // damage to 34 groups of ships, from McCullagh and Nelder, and in R as MASS::ships. The columns are the type,
        // the year they were built, the first year of the period, the months of service and the incidents
        (char Type, int Year, int Period, double Months, int Incidents)[] ships =
        [
            ('A', 60, 60, 127, 0), ('A', 60, 75, 63, 0), ('A', 65, 60, 1095, 3), ('A', 65, 75, 1095, 4),
            ('A', 70, 60, 1512, 6), ('A', 70, 75, 3353, 18), ('A', 75, 75, 2244, 11),
            ('B', 60, 60, 44882, 39), ('B', 60, 75, 17176, 29), ('B', 65, 60, 28609, 58), ('B', 65, 75, 20370, 53),
            ('B', 70, 60, 7064, 12), ('B', 70, 75, 13099, 44), ('B', 75, 75, 7117, 18),
            ('C', 60, 60, 1179, 1), ('C', 60, 75, 552, 1), ('C', 65, 60, 781, 0), ('C', 65, 75, 676, 1),
            ('C', 70, 60, 783, 6), ('C', 70, 75, 1948, 2), ('C', 75, 75, 274, 1),
            ('D', 60, 60, 251, 0), ('D', 60, 75, 105, 0), ('D', 65, 60, 288, 0), ('D', 65, 75, 192, 0),
            ('D', 70, 60, 349, 2), ('D', 70, 75, 1208, 11), ('D', 75, 75, 2051, 4),
            ('E', 60, 60, 45, 0), ('E', 65, 60, 789, 7), ('E', 65, 75, 437, 7), ('E', 70, 60, 1157, 5),
            ('E', 70, 75, 2161, 12), ('E', 75, 75, 542, 1)
        ];
        var x = Matrix<double>.Create(ships.Length, 6, (i, j) =>
            j < 4 ? (ships[i].Type == "BCDE"[j] ? 1 : 0) : j == 4 ? ships[i].Year : ships[i].Period);

        var fit = PoissonRegression.Fit(
            x, [.. ships.Select(ship => ship.Incidents)], [.. ships.Select(ship => ship.Months)]);

        // glm(incidents ~ offset(log(service)) + type + year + period, poisson) in R, from a course of Purdue
        // University (stat526, 2018), which also has summary(..., dispersion = 2.438925)
        Assert.Equal(-10.079076, fit.Intercept, tolerance: 1e-6);
        AssertClose([-0.546090, -0.632631, -0.232257, 0.405975, 0.042247, 0.023705], fit.Slopes, 1e-6);
        Assert.Equal(2.438925, fit.Dispersion, tolerance: 1e-6);
        Assert.Equal(0.178415, fit.StandardErrorOfSlope(0), tolerance: 1e-6);
        Assert.Equal(0.008091, fit.StandardErrorOfSlope(5), tolerance: 1e-6);
        AssertTest(-3.061, 0.002208, Normal.Standard, fit.TestSlope(0), tolerance: 5e-4);

        var quasi = fit.AsQuasiPoisson();
        Assert.Equal(0.27863, quasi.StandardErrorOfSlope(0), tolerance: 1e-5);
        Assert.Equal(0.01264, quasi.StandardErrorOfSlope(5), tolerance: 1e-5);

        // whether the type matters: from mpmath, with 40 digits
        var type = quasi.TestSlopes(0..4);
        Assert.Equal(2.59679137171282, type.Statistic, 1e-8);
        Assert.Equal(0.0586693033206, type.PValue, 1e-8);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1000)]
    [InlineData(1e100)]
    public void Fit_WhenExposuresHaveAnotherUnit_OnlyChangesTheIntercept(double scale)
    {
        // from mpmath, as above. In a unit that is 1,000 times smaller, the rate is too
        double[] x = [1, 2, 3, 4, 5, 6];
        int[] y = [1, 0, 6, 3, 4, 12];
        double[] exposures = [1, 0.5, 4, 2, 1.5, 3];

        var fit = PoissonRegression.Fit(x, y, [.. exposures.Select(exposure => scale * exposure)]);

        Assert.Equal(-0.766030111682482 - Math.Log(scale), fit.Intercept, Tolerance);
        Assert.Equal(0.353178023981419, fit.Slopes[0], Tolerance);
        Assert.Equal(0.227333584784994, fit.Dispersion, Tolerance);
        Assert.Equal(0.141667159345, fit.StandardErrorOfSlope(0), 1e-5);
    }

    [Fact]
    public void Fit_WhenThereAreNoInputs_GivesTheMean()
    {
        var fit = PoissonRegression.Fit(new Matrix<double>(4, 0), [1, 0, 5, 2]);

        Assert.Equal(2, fit.Predict([]), 1e-15);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(200_000_000)] // their sum is more than an int can hold
    public void Fit_WhenCountsAreLarge_KeepsTheSlope(int size)
    {
        // the slope does not change if every count is so many times as large. 0.5411401504462 is from mpmath
        int[] y = [1, 0, 3, 2, 5, 9];

        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5, 6], [.. y.Select(count => size * count)]);

        Assert.Equal(0.5411401504462, fit.Slopes[0], Tolerance);
    }

    [Fact]
    public void Fit_WhenAZeroIsFarAway_LeavesTheOthersTheirSay()
    {
        // at -2000 the mean rounds to 0, so with or without that point the curve is the same
        double[] x = [1, 2, 3, 4, 5, 6];
        int[] y = [1, 0, 3, 2, 5, 9];
        var expected = PoissonRegression.Fit(x, y);

        var fit = PoissonRegression.Fit([.. x, -2000], [.. y, 0]);

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], Tolerance);
        Assert.Equal(4 * expected.Dispersion, 5 * fit.Dispersion, 1e-7);
    }

    [Fact]
    public void Fit_WhenOneCountIsMuchLarger_FindsTheSteepCurve()
    {
        // the counts add up to 1001, and so do the means. A whole step from the start goes much too far
        var fit = PoissonRegression.Fit([0, 1, 2, 3], [0, 0, 1, 1000]);

        double[] means = [fit.Predict(0), fit.Predict(1), fit.Predict(2), fit.Predict(3)];
        Assert.Equal(1001, means.Sum(), 1e-6);
        Assert.Equal(2 * 1 + 3 * 1000, means.Select((mean, x) => x * mean).Sum(), 1e-6);
    }

    [Fact]
    public void Fit_WhenSamplesAreHard_ThrowsForThoseThatAreSeparated()
    {
        // linear programming (scipy.optimize.linprog) found these samples to be separated, and the others not
        int[] separated =
        [
            10, 12, 17, 32, 34, 35, 39, 42, 50, 54, 64, 78, 89, 92, 97, 98, 101, 102, 112, 117, 138, 143, 153, 167,
            172, 187, 197
        ];
        var random = new Random(1);

        var refused = Enumerable.Range(0, 200).Where(sample => Refuses(sample % 5)).ToArray();

        Assert.Equal(separated, refused);

        bool Refuses(int kind)
        {
            var x = HardInputs.Draw(kind, random);
            var y = Enumerable.Range(0, x.Rows)
                .Select(i => new Poisson(Math.Exp(Math.Min(x[i, 0], 5) - 2)).Sample(random)).ToArray();
            if (y.All(count => count == 0)) return false;

            try
            {
                PoissonRegression.Fit(x, y);
                return false;
            }
            catch (CalculationException error)
            {
                // where two inputs are almost equal, rounding can hide the separation, and the message names that
                if (kind != 3) Assert.Contains("separates some zeros", error.Message);
                return true;
            }
        }
    }

    [Fact]
    public void Intervals_WhenCountsAreAPoisson_ContainTheTruthAsOftenAsTheySay()
    {
        var random = new Random(1);

        var (plain, quasi) = CountHits(mean => new Poisson(mean).Sample(random), random);

        AssertShare(0.95, plain.Slope, Samples);
        AssertShare(0.95, plain.Mean, Samples);
        AssertShare(0.95, quasi.Slope, Samples);
        AssertShare(0.95, quasi.Mean, Samples);
    }

    [Fact]
    public void Intervals_WhenCountsVaryFourTimesAsMuch_NeedTheDispersion()
    {
        // a negative binomial with four times the variance of a Poisson
        var random = new Random(1);

        var (plain, quasi) = CountHits(
            mean => NegativeBinomial.CountingFailures(mean / 3, 0.25).Sample(random), random);

        AssertShare(0.95, quasi.Slope, Samples);
        AssertShare(0.95, quasi.Mean, Samples);

        // an error that is half as large as it should be: a normal is within 0.98 of its mean in 67% of draws
        Assert.InRange(plain.Slope, 0.6 * Samples, 0.75 * Samples);
        Assert.InRange(plain.Mean, 0.6 * Samples, 0.75 * Samples);
    }

    // ----- no answer ------

    [Fact]
    public void Fit_WhenNothingHappensInAGroup_NamesTheGroup()
    {
        // input 1 marks the group, which is the last three. The lower its mean, the more likely its counts
        var x = Matrix<double>.From([[1, 0], [2, 0], [3, 0], [4, 0], [2, 1], [3, 1], [4, 1]]);

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, [2, 1, 4, 3, 0, 0, 0]));

        Assert.StartsWith("Input 1 separates some zeros", error.Message);
    }

    [Fact]
    public void Fit_WhenNothingHappensInTheGroupWithoutAColumn_PointsToThatGroup()
    {
        // the first three points are the group that was left out, as one has to be. The columns mark the other two
        var x = Matrix<double>.From([[0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]);
        int[] y = [0, 0, 0, 2, 0, 4, 3, 5, 1];

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, y));

        Assert.Contains("merge a category of zeros, which may have no column", error.Message);

        // the advice works: without input 0, its group is merged with the one that was left out
        var merged = PoissonRegression.Fit(x.Column(1), y);
        Assert.Equal(1, merged.Predict(0), Tolerance);
    }

    [Fact]
    public void Fit_WhenAGroupHasOneEvent_FindsItsMean()
    {
        // one event in the group is enough, as one no is for a yes or no
        var fit = PoissonRegression.Fit([0, 0, 0, 1, 1, 1], [2, 3, 4, 0, 1, 0]);

        Assert.Equal(1.0 / 3, fit.Predict(1), Tolerance);
    }

    [Fact]
    public void Fit_WhenAnInputIsMadeFromAnother_SaysWhichOne()
    {
        var x = Matrix<double>.From([[1, 3], [2, 5], [3, 7], [4, 9], [5, 11]]);

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, [1, 0, 2, 3, 3]));

        Assert.Contains("a linear combination of the others", error.Message);
    }

    [Fact]
    public void Fit_WhenPointsDoNotFit_Throws()
    {
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [1, 2]));
        Assert.Throws<ArgumentException>("x", () => PoissonRegression.Fit([1, 2], [1, 2]));
        Assert.Throws<ArgumentException>("x", () => PoissonRegression.Fit([1, double.NaN, 3], [1, 2, 3]));
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [1, -2, 3]));
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [0, 0, 0]));
        Assert.Throws<ArgumentException>("exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, 2]));
        Assert.Throws<ArgumentException>("exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, 0, 1]));
        Assert.Throws<ArgumentException>(
            "exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, double.PositiveInfinity, 1]));
    }

    [Fact]
    public void Questions_WhenTheyDoNotFitTheCurve_Throw()
    {
        var fit = TwoGroups();

        Assert.Throws<ArgumentException>("x", () => fit.Predict([1, 2]));
        Assert.Throws<ArgumentException>("x", () => fit.Predict(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.StandardErrorOfSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.TestSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.ConfidenceIntervalForSlope(-1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => fit.ConfidenceIntervalAt(1, 95));
    }

    [Fact]
    public void Results_WhenSlopesAreChanged_StayThoseOfTheFit()
    {
        var fit = TwoGroups();
        var interval = fit.ConfidenceIntervalForSlope(0, 0.95);

        fit.Slopes[0] = 100;

        Assert.Equal(16, fit.Predict(1), Tolerance);
        Assert.Equal(interval, fit.ConfidenceIntervalForSlope(0, 0.95));
    }

    /// <summary>
    /// How many 95% intervals contain the true slope, and the true mean at 1, for samples of 60 counts with the mean
    /// exp(1 + 0.3 * x).
    /// </summary>
    private static ((int Slope, int Mean) Plain, (int Slope, int Mean) Quasi) CountHits(
        Func<double, int> draw, Random random)
    {
        var normal = Normal.FromStandardDeviation(0, 1);
        var fits = new PoissonRegression[Samples];
        for (var sample = 0; sample < Samples; sample++)
        {
            var x = normal.Sample(random, 60);
            fits[sample] = PoissonRegression.Fit(x, [.. x.Select(value => draw(Math.Exp(1 + 0.3 * value)))]);
        }

        return (Hits(fits), Hits([.. fits.Select(fit => fit.AsQuasiPoisson())]));

        static (int Slope, int Mean) Hits(PoissonRegression[] fits) => (
            fits.Count(fit => Contains(fit.ConfidenceIntervalForSlope(0, 0.95), 0.3)),
            fits.Count(fit => Contains(fit.ConfidenceIntervalAt(1, 0.95), Math.Exp(1.3))));

        static bool Contains(ConfidenceInterval interval, double value) =>
            interval.Lower <= value && value <= interval.Upper;
    }

    private static void AssertInterval(double lower, double upper, ConfidenceInterval actual, double tolerance)
    {
        Assert.Equal(lower, actual.Lower, tolerance);
        Assert.Equal(upper, actual.Upper, tolerance);
    }

    private static void AssertTest(
        double statistic,
        double pValue,
        IContinuousDistribution distribution,
        HypothesisTestResult<IContinuousDistribution> actual,
        double tolerance = 1e-4)
    {
        Assert.Equal(statistic, actual.Statistic, tolerance);
        Assert.Equal(pValue, actual.PValue, tolerance * pValue);
        Assert.Equal(distribution, actual.NullDistribution);
    }

    private static PoissonRegression TwoGroups() => PoissonRegression.Fit([0, 0, 1, 1], [2, 6, 12, 20]);
}
