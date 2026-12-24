using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestComparisonTests
{
    // minutes until a headache is gone with three brands of tablet, from the documentation of scipy.stats.tukey_hsd
    private static readonly double[][] Headaches =
        [[24.5, 23.5, 26.4, 27.1, 29.9], [28.4, 34.2, 29.5, 32.2, 30.1], [26.1, 28.3, 24.3, 26.2, 27.8]];

    [Fact]
    public void Tukey_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        var comparisons = HypothesisTest.Tukey(Headaches, confidence: 0.95);

        Assert.Equal([(0, 1), (0, 2), (1, 2)], comparisons.Select(pair => (pair.First, pair.Second)));
        AssertClose(-4.6, 0.014448326736404171, -8.249159003581331, -0.9508409964186719, comparisons[0]);
        AssertClose(-0.26, 0.9803107240941081, -3.909159003581331, 3.389159003581328, comparisons[1]);
        AssertClose(4.34, 0.020331136739718314, 0.6908409964186704, 7.98915900358133, comparisons[2]);
    }

    [Fact]
    public void Tukey_WhenTheMeansAreEqual_HasThePValueThatSimulationFinds()
    {
        // the first pair is 4.6 apart. Count how often three groups of 5 from one population have a pair that far apart
        const int Samples = 20_000;
        var random = new Random(1);
        var pValue = HypothesisTest.Tukey(Headaches, confidence: 0.95)[0].PValue;
        var observed = LargestDifference(Headaches);

        var asExtreme = 0;
        for (var i = 0; i < Samples; i++)
        {
            double[][] groups = [.. Headaches.Select(group => Normal.FromVariance(0, 1).Sample(random, group.Length))];
            if (LargestDifference(groups) >= observed) asExtreme++;
        }

        AssertShare(pValue, asExtreme, Samples);

        // in standard deviations, estimated within the groups
        static double LargestDifference(double[][] groups)
        {
            var means = groups.Select(group => group.Mean());
            var variance = groups.Average(group => group.SampleVariance());

            return (means.Max() - means.Min()) / Math.Sqrt(variance);
        }
    }

    [Fact]
    public void Tukey_WhenThePValueIsTiny_KeepsItsDigits()
    {
        // eleven values around 0 and as many around d, and in the middle. The deviation of a mean is root(11 / 11) = 1
        // so the first and the last group are 20 apart in the studentized range, with 30 degrees of freedom
        double[] spread = [.. Enumerable.Range(-5, 11).Select(i => (double)i)];
        double[][] groups =
            [spread, [.. spread.Select(value => value + 10)], [.. spread.Select(value => value + 20)]];

        // worked out to 30 digits in Python's mpmath
        var expected = 2.4767420537504676e-14;
        Assert.Equal(expected, HypothesisTest.Tukey(groups, confidence: 0.95)[1].PValue, expected * 1e-10);
    }

    [Fact]
    public void Tukey_WhenThereAreTwoGroups_IsPooledT()
    {
        double[] first = [0, 2];
        double[] second = [2, 3, 5, 6];

        var pair = HypothesisTest.Tukey([first, second], confidence: 0.95)[0];

        // the means are 3 apart with a standard error of 1.5, as in the test of PooledT, and 4 degrees of freedom
        var margin = 1.5 * new StudentT(4).Quantile(0.975);
        AssertClose(-3, HypothesisTest.PooledT(first, second).PValue, -3 - margin, -3 + margin, pair);
    }

    [Fact]
    public void Tukey_WhenTwoGroupsHaveManyValues_IsPooledT()
    {
        // with 998 degrees of freedom the estimated deviation hardly varies, so its density is a narrow spike
        double[] first = [.. Enumerable.Range(0, 500).Select(i => i / 500.0)];
        double[] second = [.. first.Select(value => value + 0.1)];

        var expected = HypothesisTest.PooledT(first, second).PValue;
        Assert.Equal(expected, HypothesisTest.Tukey([first, second], confidence: 0.95)[0].PValue, 1e-10 * expected);
    }

    [Theory]
    [InlineData(1e-8)]
    [InlineData(1e-12)]
    public void Tukey_WhenMeansAreNearlyEqual_HasAPValueOfAtMostOne(double gap)
    {
        // the p-value is a sum of many terms, and here rounding takes that to 1.000000000000002
        var pValue = HypothesisTest.Tukey([[1, 2, 3], [1 + gap, 2 + gap, 3 + gap], [1, 2, 3]], 0.95)[0].PValue;

        Assert.InRange(pValue, 1 - 1e-12, 1);
    }

    [Fact]
    public void GamesHowell_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        var comparisons = HypothesisTest.GamesHowell(Headaches, confidence: 0.95);

        // from scipy.stats.tukey_hsd with equal_var=False
        AssertClose(-4.6, 0.039058048129093526, -8.94354168053388, -0.2564583194661241, comparisons[0]);
        AssertClose(-0.26, 0.978816392332366, -4.169152261787778, 3.6491522617877745, comparisons[1]);
        AssertClose(4.34, 0.02470244928926757, 0.6561500838785737, 8.023849916121426, comparisons[2]);
    }

    [Fact]
    public void GamesHowell_WhenThereAreTwoGroups_IsWelchT()
    {
        double[] first = [1, 3, 8];
        double[] second = [2, 9, 11, 14, 35];

        var pair = HypothesisTest.GamesHowell([first, second], confidence: 0.95)[0];

        Assert.Equal(HypothesisTest.WelchT(first, second).PValue, pair.PValue, precision: 10);
    }

    [Fact]
    public void Comparisons_WhenThereAreFiveGroups_AgreeWithSciPy()
    {
        // the second and third of five groups, from scipy.stats.tukey_hsd with a confidence of 0.99
        var tukey = HypothesisTest.Tukey(HypothesisTestMeanTests.MusselScars, confidence: 0.99)[4];
        Assert.Equal((1, 2), (tukey.First, tukey.Second));
        Assert.Equal(0.0009253358815508594, tukey.PValue, precision: 12);
        Assert.Equal(-0.05165600701805541, tukey.Interval.Lower, precision: 10);

        var gamesHowell = HypothesisTest.GamesHowell(HypothesisTestMeanTests.MusselScars, confidence: 0.99)[4];
        Assert.Equal(0.015649355250653474, gamesHowell.PValue, precision: 12);
        Assert.Equal(-0.05950740019031339, gamesHowell.Interval.Lower, precision: 10);
    }

    [Theory]
    [InlineData(1e-10)]
    [InlineData(1 - 1e-15)]
    public void Comparisons_WhenTheConfidenceIsExtreme_StillFindTheInterval(double confidence)
    {
        // an interval that ends at 0 has a p-value of 1 - confidence, so move the second group to that end
        double[] first = [1, 2, 3, 4, 5];
        double[] third = [2, 4, 5, 6, 8];
        var margin = HypothesisTest.Tukey([first, first, third], confidence)[0].Interval.Upper;
        double[] second = [.. first.Select(value => value + margin)];

        var pValue = HypothesisTest.Tukey([first, second, third], confidence)[0].PValue;

        Assert.Equal(1 - confidence, pValue, 1e-6 * (1 - confidence));
    }

    [Fact]
    public void Comparisons_WhenTheUnitsOrTheOrderChange_GiveTheSameAnswer()
    {
        double[][] scaled = [.. Headaches.Reverse().Select(group => group.Select(value => value * 1e100).ToArray())];

        // the first pair of the original is the last pair of the reverse, the other way round
        var original = HypothesisTest.GamesHowell(Headaches, confidence: 0.95)[0];
        var reversed = HypothesisTest.GamesHowell(scaled, confidence: 0.95)[2];

        Assert.Equal(original.PValue, reversed.PValue, precision: 10);
        Assert.Equal(original.Interval.Lower, -reversed.Interval.Upper / 1e100, precision: 8);
    }

    [Fact]
    public void Comparisons_WhenTheArgumentsAreWrong_Throw()
    {
        Assert.Throws<ArgumentException>("groups", () => HypothesisTest.Tukey([[1, 2]], 0.95));
        Assert.Throws<ArgumentException>("groups[1]", () => HypothesisTest.Tukey([[1, 2], [1]], 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => HypothesisTest.Tukey(Headaches, 95));
        Assert.Throws<CalculationException>(() => HypothesisTest.Tukey([[1, 1], [2, 2]], 0.95));
        Assert.Throws<ArgumentException>("groups[0]", () => HypothesisTest.GamesHowell([[1], [1, 2]], 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => HypothesisTest.GamesHowell(Headaches, 1));
        Assert.Throws<CalculationException>(() => HypothesisTest.GamesHowell([[1, 2], [3, 3]], 0.95));
    }

    [Fact]
    public async Task Comparisons_WhenTheVarianceIsTooSmallForADouble_ThrowAndDoNotHang()
    {
        // 1e-162 squared is below the smallest double, so a standard error rounds to 0, and 0 / 0 is NaN. A loop that
        // waits for its terms to become small would wait for ever, and then this fails after the limit
        var limit = TimeSpan.FromSeconds(30);
        var stop = TestContext.Current.CancellationToken;
        double[] first = [-3e-162, -1e-162, 0, 1e-162, 3e-162];
        double[][] groups = [first, first, [.. first.Select(value => value + 2e-162)]];

        await Assert.ThrowsAsync<CalculationException>(
            () => Task.Run(() => HypothesisTest.Tukey(groups, confidence: 0.95)).WaitAsync(limit, stop));
        await Assert.ThrowsAsync<CalculationException>(
            () => Task.Run(() => HypothesisTest.GamesHowell(groups, confidence: 0.95)).WaitAsync(limit, stop));
    }

    private static void AssertClose(
        double difference, double pValue, double lower, double upper, GroupComparison actual)
    {
        Assert.Equal(difference, actual.Difference, precision: 12);
        Assert.Equal(pValue, actual.PValue, precision: 10);
        Assert.Equal(lower, actual.Interval.Lower, precision: 8);
        Assert.Equal(upper, actual.Interval.Upper, precision: 8);
        Assert.Equal(0.95, actual.Interval.Confidence);
    }
}
