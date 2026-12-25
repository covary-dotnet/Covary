using System.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestMeanTests
{
    // the extra hours of sleep that two drugs gave the same ten people, from Student's paper of 1908
    private static readonly double[] SleepWithFirstDrug = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];
    private static readonly double[] SleepWithSecondDrug = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];

    // the size of a muscle scar of mussels from five places, from the documentation of scipy.stats.f_oneway
    internal static readonly double[][] MusselScars = [
        [0.0571, 0.0813, 0.0831, 0.0976, 0.0817, 0.0859, 0.0735, 0.0659, 0.0923, 0.0836],
        [0.0873, 0.0662, 0.0672, 0.0819, 0.0749, 0.0649, 0.0835, 0.0725],
        [0.0974, 0.1352, 0.0817, 0.1016, 0.0968, 0.1064, 0.105],
        [0.1033, 0.0915, 0.0781, 0.0685, 0.0677, 0.0697, 0.0764, 0.0689],
        [0.0703, 0.1026, 0.0956, 0.0973, 0.1039, 0.1045]];

    [Fact]
    public void OneSampleT_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the mean is 2 and the variance is 2, so the standard error is root(2 / 2) = 1, and t = (2 - 0) / 1
        var result = HypothesisTest.OneSampleT([1, 3], mean: 0);

        // with 1 degree of freedom, the area between -t and t is 2 * atan(t) / pi
        Assert.Equal(2, result.Statistic, precision: 12);
        Assert.Equal(1 - 2 * Math.Atan(2) / Math.PI, result.PValue, precision: 12);
    }

    [Fact]
    public void OneSampleT_WhenGivenStudentsSleepData_AgreesWithR()
    {
        var result = HypothesisTest.OneSampleT([.. SleepWithFirstDrug, .. SleepWithSecondDrug], mean: 0);

        // in R, t.test(sleep$extra) prints t = 3.413, df = 19, p-value = 0.002918
        Assert.Equal(3.413, result.Statistic, precision: 3);
        Assert.Equal(0.002918, result.PValue, precision: 6);
    }

    [Fact]
    public void OneSampleT_WhenThePValueIsTiny_KeepsItsDigits()
    {
        double[] values = [.. Enumerable.Range(1, 20).Select(i => (double)i)];

        // worked out to 40 digits in Python's mpmath. 1 minus the area below t would give 0
        var expected = 7.57361655061096892e-26;
        Assert.Equal(expected, HypothesisTest.OneSampleT(values, mean: -100).PValue, expected * 1e-11);
    }

    [Fact]
    public void PairedT_WhenGivenStudentsSleepData_AgreesWithR()
    {
        var result = HypothesisTest.PairedT(SleepWithFirstDrug, SleepWithSecondDrug);

        // in R, with(sleep, t.test(extra[group == 1], extra[group == 2], paired = TRUE)) prints t = -4.0621, df = 9,
        // p-value = 0.002833
        Assert.Equal(-4.0621, result.Statistic, precision: 4);
        Assert.Equal(0.002833, result.PValue, precision: 6);

        // WelchT gives 0.079, because people differ a lot, and that hides the drugs. The differences leave it out, and
        // their interval does not contain 0. In R, t.test(second - first) gives 0.7001 to 2.4599
        double[] differences = [.. SleepWithSecondDrug.Zip(SleepWithFirstDrug, (b, a) => b - a)];
        var interval = ConfidenceInterval.ForMean(differences, 0.95);

        Assert.Equal(0.7001, interval.Lower, precision: 4);
        Assert.Equal(2.4599, interval.Upper, precision: 4);
    }

    [Fact]
    public void WelchT_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the means are 1 and 5, and both variances are 2, so each mean has a variance of 2 / 2 = 1
        // t = (1 - 5) / root(1 + 1) = -2.83, and equal shares give 1 / (0.25 / 1 + 0.25 / 1) = 2 degrees of freedom
        var result = HypothesisTest.WelchT([0, 2], [4, 6]);

        // with 2 degrees of freedom, the area between -t and t is t / root(2 + t^2) = root(8 / 10)
        Assert.Equal(-Math.Sqrt(8), result.Statistic, precision: 12);
        Assert.Equal(1 - Math.Sqrt(0.8), result.PValue, precision: 12);
    }

    [Fact]
    public void WelchT_WhenGivenStudentsSleepData_AgreesWithR()
    {
        var result = HypothesisTest.WelchT(SleepWithFirstDrug, SleepWithSecondDrug);

        // in R, t.test(extra ~ group, data = sleep) prints t = -1.8608, df = 17.776, p-value = 0.07939
        Assert.Equal(-1.8608, result.Statistic, precision: 4);
        Assert.Equal(0.07939, result.PValue, precision: 5);
    }

    [Fact]
    public void WelchT_WhenOneGroupDoesNotVary_TestsTheOtherAgainstItsValue()
    {
        // only the first mean is uncertain, so this asks whether 10 is a likely mean for the population of the first
        // the p-value is 0.05 when 10 is exactly at the end of the 95% interval, so move the first group there
        double[] values = [1, 3, 8];
        var upper = ConfidenceInterval.ForMean(values, 0.95).Upper;
        double[] moved = [.. values.Select(value => value + 10 - upper)];

        Assert.Equal(0.05, HypothesisTest.WelchT(moved, [10, 10, 10, 10]).PValue, precision: 12);
    }

    [Fact]
    public void WelchT_WhenTheMeansAreEqual_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // the smaller group varies more. PooledT assumes equal variances, and here its p-value would be 0.05 or less in
        // 15% of samples
        const int Samples = 10_000;
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var steady = Normal.FromStandardDeviation(5, 1).Sample(random, 20);
            var varied = Normal.FromStandardDeviation(5, 3).Sample(random, 10);
            pValues[i] = HypothesisTest.WelchT(steady, varied).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void PooledT_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the means are 1 and 4, and the squared distances from them add up to 2 and 10
        // the variance is 12 / 4 = 3, and the standard error is root(3 / 2 + 3 / 4) = 1.5, so t = (1 - 4) / 1.5 = -2
        var result = HypothesisTest.PooledT([0, 2], [2, 3, 5, 6]);

        // with 4 degrees of freedom, the area between -t and t is s * (3 - s^2) / 2, where s = t / root(4 + t^2)
        Assert.Equal(-2, result.Statistic, precision: 12);
        Assert.Equal(1 - 1.25 / Math.Sqrt(2), result.PValue, precision: 12);
    }

    [Fact]
    public void PooledT_WhenGivenStudentsSleepData_AgreesWithR()
    {
        var result = HypothesisTest.PooledT(SleepWithFirstDrug, SleepWithSecondDrug);

        // in R, t.test(extra ~ group, data = sleep, var.equal = TRUE) prints t = -1.8608, df = 18, p-value = 0.07919
        Assert.Equal(-1.8608, result.Statistic, precision: 4);
        Assert.Equal(0.07919, result.PValue, precision: 5);
    }

    [Fact]
    public void Tests_WhenTheirStatisticHasADistribution_GiveTheDegreesOfFreedomThatRPrints()
    {
        // in R, t.test(extra ~ group, data = sleep) prints df = 17.776
        var welch = HypothesisTest.WelchT(SleepWithFirstDrug, SleepWithSecondDrug);
        Assert.Equal(17.776, welch.NullDistribution.DegreesOfFreedom, precision: 3);

        // oneway.test prints num df = 1.000, denom df = 17.776
        var anova = HypothesisTest.WelchAnova([SleepWithFirstDrug, SleepWithSecondDrug]);
        Assert.Equal(1, anova.NullDistribution.NumeratorDegrees);
        Assert.Equal(17.776, anova.NullDistribution.DenominatorDegrees, precision: 3);
    }

    [Fact]
    public void WelchT_WhenTheSignWasPredicted_GivesTheOneSidedPValueToo()
    {
        // t is negative. If that was predicted, the p-value is half of the two-sided one
        var result = HypothesisTest.WelchT(SleepWithFirstDrug, SleepWithSecondDrug);

        Assert.Equal(
            result.PValue / 2, result.NullDistribution.CumulativeProbability(result.Statistic), precision: 14);
        Assert.Equal(
            1 - result.PValue / 2, result.NullDistribution.ProbabilityAbove(result.Statistic), precision: 14);
    }

    [Fact]
    public void Tests_WhenTheirResultsHaveDifferentDistributions_FitInOneList()
    {
        HypothesisTestResult[] results = [
            HypothesisTest.WelchT(SleepWithFirstDrug, SleepWithSecondDrug),
            HypothesisTest.WelchAnova([SleepWithFirstDrug, SleepWithSecondDrug]),
            HypothesisTest.MannWhitney(SleepWithFirstDrug, SleepWithSecondDrug)];

        Assert.All(results, result => Assert.InRange(result.PValue, 0.05, 0.1));
    }

    [Fact]
    public void TTests_WhenTheMeansAreAsExpected_HaveAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        const int Samples = 2_000;
        var population = Normal.FromVariance(5, 4);
        var random = new Random(1);

        var pValues = new double[3][];
        for (var test = 0; test < 3; test++) pValues[test] = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var first = population.Sample(random, 6);
            var second = population.Sample(random, 6);
            pValues[0][i] = HypothesisTest.OneSampleT(first, mean: 5).PValue;
            pValues[1][i] = HypothesisTest.PairedT(first, second).PValue;
            pValues[2][i] = HypothesisTest.PooledT(first, second).PValue;
        }

        Assert.All(pValues, AssertShareBelowEachLevel);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void TTests_WhenTheUnitsChange_GiveTheSameAnswer(double unit)
    {
        double[] first = [.. SleepWithFirstDrug.Select(hours => hours * unit)];
        double[] second = [.. SleepWithSecondDrug.Select(hours => hours * unit)];

        AssertSame(
            HypothesisTest.OneSampleT(SleepWithFirstDrug, mean: 2), HypothesisTest.OneSampleT(first, mean: 2 * unit));
        AssertSame(
            HypothesisTest.PairedT(SleepWithFirstDrug, SleepWithSecondDrug), HypothesisTest.PairedT(first, second));
        AssertSame(
            HypothesisTest.PooledT(SleepWithFirstDrug, SleepWithSecondDrug), HypothesisTest.PooledT(first, second));

        static void AssertSame(HypothesisTestResult expected, HypothesisTestResult actual)
        {
            Assert.Equal(expected.Statistic, actual.Statistic, precision: 12);
            Assert.Equal(expected.PValue, actual.PValue, precision: 12);
        }
    }

    [Fact]
    public void OneWayAnova_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the means are 2, 3 and 7 around 4, so between: 3 * (4 + 1 + 9) / 2 = 21. Within: each variance is 1
        var result = HypothesisTest.OneWayAnova([[1, 2, 3], [2, 3, 4], [6, 7, 8]]);

        // with 2 and 6 degrees of freedom, the area above f is (1 + 2 * f / 6)^(-6 / 2) = 8^-3
        Assert.Equal(21, result.Statistic, precision: 12);
        Assert.Equal(1 / 512.0, result.PValue, precision: 12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e6)]
    [InlineData(1e12)]
    [InlineData(-1e14)]
    public void OneWayAnova_WhenEveryValueMovesByTheSame_KeepsEveryDigit(double by)
    {
        // whole numbers stay exact, but the means, 7/3, 11/3 and 15/2 around 33/8, are rounded to about 1e-4 at 1e12
        double[][] groups = [[1, 2, 4], [2, 4, 5], [7, 8]];
        double[][] moved = [.. groups.Select(group => group.Select(value => value + by).ToArray())];

        // the sums of squares are 793/24 between and 59/6 within, so f = (793/24 / 2) / (59/6 / 5) = 3965/472
        Assert.Equal(3965 / 472.0, HypothesisTest.OneWayAnova(moved).Statistic, 1e-13);
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(1e12)]
    [InlineData(-1e14)]
    public void Tests_WhenEveryValueMovesByTheSame_KeepEveryDigit(double by)
    {
        // whole numbers stay exact, but their means, 7/3, 11/3 and 15/2, do not
        double[][] groups = [[1, 2, 4], [2, 4, 5], [7, 8]];
        double[][] moved = [.. groups.Select(group => group.Select(value => value + by).ToArray())];

        // the mean of [1, 2, 4] minus 3, in standard errors: the variance is 7/3, so t = -2/3 / root(7/9) = -2/root(7)
        Assert.Equal(-2 / Math.Sqrt(7), HypothesisTest.OneSampleT(moved[0], 3 + by).Statistic, 1e-14);

        // 7/3 - 11/3 = -4/3, and both variances are 7/3, so t = -4/3 / root(14/9) = -4/root(14)
        Assert.Equal(-4 / Math.Sqrt(14), HypothesisTest.WelchT(moved[0], moved[1]).Statistic, 1e-14);
        Assert.Equal(-4 / Math.Sqrt(14), HypothesisTest.PooledT(moved[0], moved[1]).Statistic, 1e-14);

        Assert.Equal(
            HypothesisTest.WelchAnova(groups).Statistic, HypothesisTest.WelchAnova(moved).Statistic, 1e-12);
        double[] differences = [-4 / 3.0, -31 / 6.0, -23 / 6.0];
        Assert.Equal(differences, HypothesisTest.Tukey(moved, 0.95).Select(pair => pair.Difference), Close);
        Assert.Equal(differences, HypothesisTest.GamesHowell(moved, 0.95).Select(pair => pair.Difference), Close);

        static bool Close(double expected, double actual) => Math.Abs(expected - actual) < 1e-14;
    }

    [Fact]
    public void WelchAnova_WhenOneValueIsFarAway_KeepsTheDigitsOfTheOtherGroups()
    {
        // the group with the far value has almost no weight, so the mean of all is that of the other two, 3
        // its own mean is one standard error away, so the spread is (1 + 2 * 9/7 * (2/3)^2) / 2 = 15/14
        // the uncertainty is 1/3 + 2 * (1/2)^2 / 2 = 7/12, so f = 15/14 / (1 + 2/8 * 7/12) = 72/77
        double[] far = [-1e15, 1, 2, 3];

        Assert.Equal(72 / 77.0, HypothesisTest.WelchAnova([far, [1, 2, 4], [2, 4, 5]]).Statistic, 1e-13);
        Assert.Equal(72 / 77.0, HypothesisTest.WelchAnova([[1, 2, 4], [2, 4, 5], far]).Statistic, 1e-13);
    }

    [Fact]
    public void OneWayAnova_WhenValuesAreHuge_DoesNotOverflow()
    {
        // the values above times 2e153. The square of each distance from the mean fits in a double, but not that of
        // the sum of the distances in the last group
        // F has no units, so it stays the same
        double[][] groups = [[2e153, 4e153, 8e153], [4e153, 8e153, 1e154], [1.4e154, 1.6e154]];

        Assert.Equal(3965 / 472.0, HypothesisTest.OneWayAnova(groups).Statistic, 1e-13);
    }

    [Fact]
    public void Anovas_WhenGivenSciPysExample_AgreeWithSciPy()
    {
        var oneWay = HypothesisTest.OneWayAnova(MusselScars);
        Assert.Equal(7.121019471642447, oneWay.Statistic, precision: 11);
        Assert.Equal(0.0002812242314534544, oneWay.PValue, precision: 12);

        // with equal_var=False
        var welch = HypothesisTest.WelchAnova(MusselScars);
        Assert.Equal(5.664479494622491, welch.Statistic, precision: 11);
        Assert.Equal(0.005079648192270896, welch.PValue, precision: 12);
    }

    [Fact]
    public void Anovas_WhenThereAreTwoGroups_AreTheSquareOfT()
    {
        // in R, oneway.test(extra ~ group, data = sleep) prints F = 3.4626, denom df = 17.776, p-value = 0.07939
        double[][] groups = [SleepWithFirstDrug, SleepWithSecondDrug];

        var welch = HypothesisTest.WelchAnova(groups);
        Assert.Equal(3.4626, welch.Statistic, precision: 4);
        Assert.Equal(HypothesisTest.WelchT(groups[0], groups[1]).PValue, welch.PValue, precision: 12);

        var pooled = HypothesisTest.PooledT(groups[0], groups[1]);
        var oneWay = HypothesisTest.OneWayAnova(groups);
        Assert.Equal(pooled.Statistic * pooled.Statistic, oneWay.Statistic, precision: 12);
        Assert.Equal(pooled.PValue, oneWay.PValue, precision: 12);
    }

    [Fact]
    public void Anovas_WhenTheMeansAreEqual_HaveAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // OneWayAnova assumes equal variances. With the variances of WelchAnova here, and the last group half as large,
        // its p-value would be 0.05 or less in 17% of samples
        const int Samples = 2_000;
        var steady = Normal.FromStandardDeviation(5, 1);
        var varied = Normal.FromStandardDeviation(5, 3);
        var random = new Random(1);

        var oneWay = new double[Samples];
        var welch = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var first = steady.Sample(random, 20);
            var second = steady.Sample(random, 20);
            oneWay[i] = HypothesisTest.OneWayAnova([first, second, steady.Sample(random, 10)]).PValue;
            welch[i] = HypothesisTest.WelchAnova([first, second, varied.Sample(random, 10)]).PValue;
        }

        AssertShareBelowEachLevel(oneWay);
        AssertShareBelowEachLevel(welch);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Anovas_WhenTheUnitsOrTheOrderChange_GiveTheSameAnswer(double unit)
    {
        double[][] groups = [[1, 2, 4], [2, 3, 9, 4], [6, 7, 8]];
        double[][] changed = [.. groups.Reverse().Select(group => group.Select(value => value * unit).ToArray())];

        Assert.Equal(
            HypothesisTest.OneWayAnova(groups).PValue, HypothesisTest.OneWayAnova(changed).PValue, precision: 12);
        Assert.Equal(
            HypothesisTest.WelchAnova(groups).PValue, HypothesisTest.WelchAnova(changed).PValue, precision: 12);
    }

    [Fact]
    public void Anovas_WhenGroupsAreWrong_Throw()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Throws<CalculationException>(() => HypothesisTest.OneWayAnova([[0.1 + 0.2, 0.3], [2, 2]]));
        Assert.Throws<CalculationException>(() => HypothesisTest.WelchAnova([[1, 2], [0.1 + 0.2, 0.3]]));
        Assert.Throws<ArgumentException>("groups", () => HypothesisTest.OneWayAnova([[1, 2]]));
        Assert.Throws<ArgumentException>("groups[1]", () => HypothesisTest.WelchAnova([[1, 2], [1]]));
        Assert.Throws<ArgumentException>("groups[0]", () => HypothesisTest.OneWayAnova([[1, double.NaN], [1, 2]]));
    }

    [Fact]
    public void Permutation_WhenEverySplitCanBeListed_ReturnsTheShareThatIsAsFarApart()
    {
        // 6 values split into two groups of 3 in 20 ways. The means are 2 and 5, and only 1 2 3 | 4 5 6 and
        // 4 5 6 | 1 2 3 are 3 apart, so the exact p-value is 2 / 20
        const int Shuffles = 9_999;
        var result = HypothesisTest.Permutation([1, 2, 3], [4, 5, 6], new Random(1), Shuffles);

        Assert.Equal(-3, result.Statistic);
        AssertMean(0.1, result.PValue, 0.1 * 0.9, Shuffles);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3000)] // larger values round by more
    public void Permutation_WhenEqualDifferencesRoundDifferently_CountsThemAsEqual(double start)
    {
        // from 0, the totals are 1.0 and 1.2. Only 0.1 0.3 0.7 | 0.2 0.4 0.5 and its mirror image are closer, with 1.1
        // on both sides, so the exact p-value is 18 / 20. Comparing the doubles as they are would give about 0.7
        double[] first = [start + 0.1, start + 0.2, start + 0.7];
        double[] second = [start + 0.3, start + 0.4, start + 0.5];

        const int Shuffles = 9_999;
        var result = HypothesisTest.Permutation(first, second, new Random(1), Shuffles);

        AssertMean(0.9, result.PValue, 0.9 * 0.1, Shuffles);
    }

    [Fact]
    public void Permutation_WhenEveryValueIsTheSame_ReturnsOne()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        var result = HypothesisTest.Permutation([0.1 + 0.2, 0.3], [0.3, 0.3, 0.3], new Random(1), shuffles: 99);
        var zeros = HypothesisTest.Permutation([0, 0], [0, 0, 0], new Random(1), shuffles: 99);

        Assert.Equal(1, result.PValue);
        Assert.Equal(1, zeros.PValue);
        Assert.Equal(0, zeros.Statistic);
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(1, 1e10)]
    [InlineData(1, 1.79e15)] // microseconds since 1970
    [InlineData(1, 9007199254740492)] // up to 2^53
    [InlineData(10, 0)]
    [InlineData(10, 1e10)]
    [InlineData(1e6, 0)]
    [InlineData(1e3, 1.79e9)] // seconds since 1970, in milliseconds
    [InlineData(1e-6, 0)]
    [InlineData(1e-30, 0)] // above 2^53 whole numbers round too
    public void Permutation_WhenTheUnitsOrTheStartChange_GivesTheShareOfAllSplits(double stepsPerUnit, double start)
    {
        // two groups far apart, steps of 1 with many ties, and a value far from the rest
        double[][] samples = [[5, 10, 15, 20, 30, 40, 45, 65], [3, 1, 4, 0, 1, 7, 2, 3], [2, 14, 5, 8, 500, 11, 3, 9]];
        const int Shuffles = 4_999;

        foreach (var steps in samples)
        {
            double[] values = [.. steps.Select(step => start + step / stepsPerUnit)];
            for (var split = 2; split <= 4; split++)
            {
                var share = ShareOfSplitsAsFarApart(steps, split);
                var result = HypothesisTest.Permutation(values[..split], values[split..], new Random(1), Shuffles);

                AssertMean(share, result.PValue, share * (1 - share), Shuffles);
            }
        }
    }

    // every split, in whole numbers: the difference of the means times both counts is n * sum1 - n1 * total
    private static double ShareOfSplitsAsFarApart(double[] steps, int split)
    {
        var distances = Enumerable.Range(0, 1 << steps.Length)
            .Where(chosen => BitOperations.PopCount((uint)chosen) == split)
            .Select(chosen => steps.Where((_, i) => (chosen >> i & 1) == 1).Sum())
            .Select(sum => Math.Abs(steps.Length * sum - split * steps.Sum()))
            .ToArray();

        // the first split has the lowest bits, and so the first values
        return distances.Count(distance => distance >= distances[0]) / (double)distances.Length;
    }

    [Fact]
    public void Permutation_WhenOneWholeNumberIsHuge_StillComparesTheOthers()
    {
        // with 1e15 on either side, the other places decide. 1e15 with the largest three of 1 to 7 is the furthest
        // apart, so 2 of the 70 splits count, and with the smallest three all of them do
        double[] rest = [1, 2, 3, 4];

        var furthest = HypothesisTest.Permutation([1e15, 5, 6, 7], rest, new Random(1), shuffles: 4_999);
        var closest = HypothesisTest.Permutation([1e15, 1, 2, 3], [4, 5, 6, 7], new Random(1), shuffles: 99);

        AssertMean(2 / 70.0, furthest.PValue, 2 / 70.0, 4_999);
        Assert.Equal(1, closest.PValue);
        Assert.Equal((1e15 + 18 - 10) / 4, furthest.Statistic);
    }

    [Fact]
    public void Permutation_WhenValuesAreNotWhole_CountsAsEqualOnlyWithinTheLimit()
    {
        // of -1, 0 and 1 + 2 * more, plus 1e10, 2 of the 3 splits are as far apart if more is no more than rounding,
        // and otherwise 1. The limit is 1e-14 * 1e10 = 1e-4
        foreach (var (more, share) in new[] { (0.5e-4, 2 / 3.0), (2e-4, 1 / 3.0) })
        {
            var result = HypothesisTest.Permutation(
                [1e10 + 1 + 2 * more], [1e10 - 1, 1e10], new Random(1), shuffles: 999);

            AssertMean(share, result.PValue, 2 / 9.0, 999);
        }
    }

    [Fact]
    public void Permutation_WhenValuesAreChangesInLargerNumbers_CountsTiesInSpiteOfTheirRounding()
    {
        // each reading rises by 2.2, but 62.2 - 60 is 2.200000000000003 and 66.6 - 64.4 is 2.1999999999999886
        double[] first = [62.2 - 60, 63.7 - 61.5, 65.2 - 63, 67.2 - 65];
        double[] second = [66.6 - 64.4, 69.1 - 66.9, 71.1 - 68.9, 72.6 - 70.4];
        Assert.True(first.Min() > second.Max());

        Assert.Equal(1, HypothesisTest.Permutation(first, second, new Random(1), shuffles: 99).PValue);

        // 2.4 2.3 2.3 against 2.1 2.2 2.3: with n * sum1 - n1 * total, 6 * 7.0 - 3 * 13.6 = 1.2, and 6 of the 20 splits
        // are as far apart, those with a sum of 7.0 or 6.6
        var result = HypothesisTest.Permutation(
            [62.4 - 60, 63.8 - 61.5, 65.3 - 63], [66.5 - 64.4, 69.1 - 66.9, 71.2 - 68.9], new Random(1), 4_999);

        AssertMean(6 / 20.0, result.PValue, 6 / 20.0 * 14 / 20.0, 4_999);
    }

    [Fact]
    public void Permutation_WhenChangesAreSmallBesideTheReadings_CountsTheTiesOfTheirDecimals()
    {
        // 0 0.2 0.1 against 0.2 0.2 0.4 0.2. The first group has the lowest sum that 3 of the 7 can have, 0.3. The 0,
        // the 0.1 and any of the four 0.2s give it, so 4 of the 35 splits are as far apart
        double[] first = [77.7 - 77.7, 75.1 - 74.9, 68.7 - 68.6];
        double[] second = [74.9 - 74.7, 60.5 - 60.3, 65.9 - 65.5, 72.8 - 72.6];
        Assert.NotEqual(first[1], second[0]);

        const int Shuffles = 9_999;
        var result = HypothesisTest.Permutation(first, second, new Random(1), Shuffles);

        AssertMean(4 / 35.0, result.PValue, 4 / 35.0 * 31 / 35.0, Shuffles);
    }

    [Theory]
    [InlineData(37, 10, 1)]
    [InlineData(75, 10, 1)]
    [InlineData(75, 10, 1000)] // kg to g, which makes the rounding 1000 times as large too
    [InlineData(75, 10, 1e-6)]
    [InlineData(75, 10, 1e9)] // GHz to Hz, up to 700,000,000
    [InlineData(75, 10, -1)]
    [InlineData(300, 100, 1)]
    [InlineData(1900, 10, 1)] // the largest change is about 1/4000 of the readings
    public void Permutation_WhenValuesAreChanges_GivesTheShareOfAllSplits(int reading, int stepsPerUnit, double unit)
    {
        // each step is a change in the last decimal place of a reading, and is counted here as a whole number
        double[][] samples = [[0, 2, 1, 2, 2, 4, 2, 5], [-3, 5, 0, 1, -1, 2, 6, -3], [7, 7, 7, 7, 7, 7, 7, 7]];
        const int Shuffles = 1_999;

        foreach (var steps in samples)
        {
            double[] values =
            [
                .. steps.Select((step, i) => (double)(reading * stepsPerUnit + 13 * i))
                    .Zip(steps, (before, step) => (before + step) / stepsPerUnit - before / stepsPerUnit)
                    .Select(change => change * unit)
            ];
            for (var split = 2; split <= 4; split++)
            {
                var share = ShareOfSplitsAsFarApart(steps, split);
                var result = HypothesisTest.Permutation(values[..split], values[split..], new Random(1), Shuffles);

                AssertMean(share, result.PValue, share * (1 - share), Shuffles);
            }
        }
    }

    [Fact]
    public void Permutation_WhenOnlyTheLastValueIsNotADecimal_DoesNotRoundIt()
    {
        // one value against three: 0.3 is further from the mean of the others than 0.6, 0.6 or 1/3 would be
        // 1/3 rounded to 0.3 would make all four as far apart
        const int Shuffles = 4_999;
        var result = HypothesisTest.Permutation([0.3], [0.6, 0.6, 1 / 3.0], new Random(1), Shuffles);

        AssertMean(1 / 4.0, result.PValue, 1 / 4.0 * 3 / 4.0, Shuffles);
    }

    [Fact]
    public void Permutation_WhenStepsAreTinyBesideTheValues_TellsThemApartOnlyAsWholeNumbers()
    {
        // 1 to 9 millionths above 10 million are within 1e-12 of it, so they all count as 10 million
        double[] first = [1, 2, 3, 1, 2];
        double[] second = [7, 8, 9, 6, 8];
        static double[] Above(double[] steps) => [.. steps.Select(step => 1e7 + step * 1e-6)];

        Assert.Equal(1, HypothesisTest.Permutation(Above(first), Above(second), new Random(1), shuffles: 99).PValue);

        // as whole numbers, only this split and its mirror image of the 252 are as far apart
        const int Shuffles = 4_999;
        var result = HypothesisTest.Permutation(first, second, new Random(1), Shuffles);
        AssertMean(2 / 252.0, result.PValue, 2 / 252.0, Shuffles);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-6)]
    [InlineData(1e6)]
    public void Permutation_WhenNoTwoSplitsAreAsFarApart_CountsOnlyThoseFurther(double unit)
    {
        // roots of primes have no ties, and neither does 1e-10 beside 1
        double[] roots = [.. new[] { 2, 11, 3, 17, 5, 7, 13 }.Select(prime => Math.Sqrt(prime))];
        double[][] samples = [roots, [1, 3e-10, 1e-10, 7e-10, 0]];
        const int Shuffles = 4_999;

        foreach (var sample in samples)
        {
            var share = ShareOfSplitsAsFarApart(sample, split: 2);
            double[] values = [.. sample.Select(value => value * unit)];
            var result = HypothesisTest.Permutation(values[..2], values[2..], new Random(1), Shuffles);

            AssertMean(share, result.PValue, share * (1 - share), Shuffles);
        }
    }

    [Fact]
    public void Permutation_WhenNoShuffleIsAsFarApart_IsNotZero()
    {
        // only 2 of the 184,756 splits of 20 values into tens are as far apart as this one
        double[] low = [.. Enumerable.Range(0, 10).Select(i => (double)i)];
        double[] high = [.. Enumerable.Range(100, 10).Select(i => (double)i)];

        Assert.Equal(1 / 100.0, HypothesisTest.Permutation(low, high, new Random(1), shuffles: 99).PValue);
    }

    [Fact]
    public void Permutation_WhenThePopulationsAreTheSame_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // with 99 shuffles, the observed split is equally likely to come 1st, 2nd, ..., 100th among them
        // so the p-value is 0.01, 0.02, ..., 1 with equal probability. This holds for any shape, even with a long tail
        const int Samples = 5_000;
        var waits = new Exponential(1);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var first = waits.Sample(random, 15);
            var second = waits.Sample(random, 10);
            pValues[i] = HypothesisTest.Permutation(first, second, random, shuffles: 99).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void Permutation_WhenGroupsAreLargeAndNormal_AgreesWithWelchT()
    {
        // the means of large groups are close to normal, so both tests measure the same area. Here it is about 0.065
        const int Shuffles = 9_999;
        var random = new Random(1);
        var first = Normal.FromStandardDeviation(170, 10).Sample(random, 300);
        var second = Normal.FromStandardDeviation(173, 10).Sample(random, 300);

        var welch = HypothesisTest.WelchT(first, second);
        var permutation = HypothesisTest.Permutation(first, second, random, Shuffles);

        AssertMean(welch.PValue, permutation.PValue, welch.PValue * (1 - welch.PValue), Shuffles);
    }

    [Fact]
    public void Tests_WhenTheGroupsAreSwapped_OnlyChangeTheSign()
    {
        double[] first = [1, 3, 8];
        double[] second = [2, 9, 11, 14];

        var welch = HypothesisTest.WelchT(first, second);
        var swapped = HypothesisTest.WelchT(second, first);

        Assert.Equal(-welch.Statistic, swapped.Statistic, precision: 14);
        Assert.Equal(welch.PValue, swapped.PValue, precision: 14);

        // the shuffles are random, so only the statistic has to match
        var permutation = HypothesisTest.Permutation(first, second, new Random(1), shuffles: 99);
        var swappedPermutation = HypothesisTest.Permutation(second, first, new Random(1), shuffles: 99);

        Assert.Equal(-permutation.Statistic, swappedPermutation.Statistic);
    }

    [Fact]
    public void TTests_WhenNothingVaries_Throw()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Throws<CalculationException>(() => HypothesisTest.OneSampleT([0.1 + 0.2, 0.3, 0.3], mean: 0));
        Assert.Throws<CalculationException>(() => HypothesisTest.WelchT([0.1 + 0.2, 0.3, 0.3], [2, 2]));
        Assert.Throws<CalculationException>(() => HypothesisTest.PooledT([0.1 + 0.2, 0.3, 0.3], [2, 2]));
    }

    [Fact]
    public void PairedT_WhenEveryDifferenceIsTheSame_Throws()
    {
        // all are 0.1, but rounding makes them 0.10000000000002274, 0.09999999999990905 and 0.1
        Assert.Throws<CalculationException>(() => HypothesisTest.PairedT([1000.1, 2000.1, 0.1], [1000, 2000, 0]));
    }

    [Fact]
    public void PairedT_WhenLengthsDiffer_Throws()
    {
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.PairedT([1, 2, 3], [1, 2]));
    }

    [Fact]
    public void Tests_WhenAGroupIsTooSmall_ThrowNamingIt()
    {
        var random = new Random(1);

        Assert.Throws<ArgumentException>("values", () => HypothesisTest.OneSampleT([1], mean: 0));
        Assert.Throws<ArgumentException>("first", () => HypothesisTest.PairedT([1], [2]));
        Assert.Throws<ArgumentException>("first", () => HypothesisTest.WelchT([1], [1, 2]));
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.WelchT([1, 2], [1]));
        Assert.Throws<ArgumentException>("first", () => HypothesisTest.Permutation([], [1, 2], random));
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.Permutation([1, 2], [], random));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Tests_WhenValueIsNotFinite_ThrowNamingItsPosition(double bad)
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => HypothesisTest.OneSampleT([1, 2], bad));

        var oneSample = Assert.Throws<ArgumentException>("values", () => HypothesisTest.OneSampleT([1, bad], mean: 0));
        var paired = Assert.Throws<ArgumentException>("second", () => HypothesisTest.PairedT([1, 2], [1, bad]));
        var welch = Assert.Throws<ArgumentException>("second", () => HypothesisTest.WelchT([1, 2], [1, bad]));
        var permutation = Assert.Throws<ArgumentException>(
            "first", () => HypothesisTest.Permutation([1, bad], [1, 2], new Random(1)));

        Assert.Contains("values[1]", oneSample.Message);
        Assert.Contains("second[1]", paired.Message);
        Assert.Contains("second[1]", welch.Message);
        Assert.Contains("first[1]", permutation.Message);
    }

    [Fact]
    public void Permutation_WhenThereAreNoShuffles_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "shuffles", () => HypothesisTest.Permutation([1, 2], [3, 4], new Random(1), shuffles: 0));
    }
}
