using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class ConfidenceIntervalTests
{
    [Fact]
    public void ForMean_WhenGivenTwoValues_ReachesFromOneToTheOtherHalfTheTime()
    {
        double[] values = [0, 2];

        // the true mean is between the two when one falls on each side of it, which happens half of the time
        // so a 50% interval must run from 0 to 2
        var interval = ConfidenceInterval.ForMean(values, 0.5);

        Assert.Equal(0, interval.Lower, precision: 12);
        Assert.Equal(2, interval.Upper, precision: 12);
        Assert.Equal(0.5, interval.Confidence);
    }

    [Fact]
    public void ForMean_WhenGivenWorkedExample_ReturnsExpectedEnds()
    {
        // the mean is 4 and the sample variance (9 + 1 + 16) / 2 = 13, so the standard error is root(13 / 3) = 2.0817
        double[] values = [1, 3, 8];

        // 2 degrees of freedom have a formula: the middle 95% ends at 0.95 * root(2 / (1 - 0.95^2)) = 4.3027
        // it is a wide interval, because three values say little: 4 - 8.96 to 4 + 8.96
        var margin = 0.95 * Math.Sqrt(2 / (1 - 0.95 * 0.95)) * Math.Sqrt(13.0 / 3);
        var interval = ConfidenceInterval.ForMean(values, 0.95);

        Assert.Equal(4 - margin, interval.Lower, precision: 12);
        Assert.Equal(4 + margin, interval.Upper, precision: 12);
        Assert.Equal(interval, ConfidenceInterval.ForMean(Vector<double>.From(values), 0.95));
    }

    [Fact]
    public void ForMean_WhenRepeatedForManySamples_ContainsTheTrueMeanAsOftenAsItSays()
    {
        const int Samples = 10_000;
        var heights = Normal.FromStandardDeviation(170, 10);
        var random = new Random(1);

        var hits = 0;
        for (var i = 0; i < Samples; i++)
        {
            var interval = ConfidenceInterval.ForMean(heights.Sample(random, 5), 0.95);
            if (interval.Lower <= 170 && 170 <= interval.Upper) hits++;
        }

        // with a normal in place of StudentT, only 0.88 would contain the mean
        AssertShare(0.95, hits, Samples);
    }

    [Fact]
    public void ForMean_WhenTheValuesVaryOnlyByRounding_Throws()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Throws<CalculationException>(() => ConfidenceInterval.ForMean([5, 5, 5], 0.95));
        Assert.Throws<CalculationException>(() => ConfidenceInterval.ForMean([0, 0, 0], 0.95));
        Assert.Throws<CalculationException>(() => ConfidenceInterval.ForMean([0.1 + 0.2, 0.3, 0.3], 0.95));
    }

    [Fact]
    public void ForMean_WhenTheValuesVaryALittle_StillGivesTheInterval()
    {
        // 0 and 2 as in the first test, but a billionth apart and far from 0
        var interval = ConfidenceInterval.ForMean([1000, 1000 + 2e-9], 0.5);

        Assert.Equal(0, interval.Lower - 1000, tolerance: 1e-12);
        Assert.Equal(2e-9, interval.Upper - 1000, tolerance: 1e-12);
    }

    [Fact]
    public void ForMean_WhenGivenOneValue_Throws()
    {
        double[] values = [5];

        Assert.Throws<ArgumentException>("values", () => ConfidenceInterval.ForMean(values, 0.95));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(95)]
    [InlineData(double.NaN)]
    public void ForMean_WhenConfidenceIsNotInsideZeroToOne_Throws(double confidence)
    {
        double[] values = [1, 2];

        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => ConfidenceInterval.ForMean(values, confidence));
    }

    [Fact]
    public void ForDifference_WhenGivenWorkedExample_ReturnsExpectedEnds()
    {
        // the means are 5 and 2, and both variances are 2, so the standard error is root(2 / 2 + 2 / 2) = 1.4142
        double[] first = [4, 6];
        double[] second = [1, 3];

        // equal variances leave 1 + 1 = 2 degrees of freedom, and the 4.3027 of ForMean above: 3 - 6.08 to 3 + 6.08
        var margin = 0.95 * Math.Sqrt(2 / (1 - 0.95 * 0.95)) * Math.Sqrt(2);
        var interval = ConfidenceInterval.ForDifferenceOfMeans(first, second, 0.95);

        Assert.Equal(3 - margin, interval.Lower, precision: 12);
        Assert.Equal(3 + margin, interval.Upper, precision: 12);
        Assert.Equal(0.95, interval.Confidence);
    }

    [Fact]
    public void ForDifference_WhenGivenStudentsSleepData_AgreesWithR()
    {
        // the extra hours of sleep that two drugs gave ten patients (Student, 1908). R prints -3.3654832 to 0.2054832
        // for t.test(extra ~ group, data = sleep), and these digits are from SciPy's ttest_ind with equal_var=False
        double[] first = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];
        double[] second = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];

        var independent = ConfidenceInterval.ForDifferenceOfMeans(first, second, 0.95);

        Assert.Equal(-3.3654832307117104, independent.Lower, precision: 11);
        Assert.Equal(0.20548323071171137, independent.Upper, precision: 11);

        // they were the same ten patients, so the pairs say much more. From SciPy's ttest_rel
        var paired = ConfidenceInterval.ForMean([.. first.Zip(second, (a, b) => a - b)], 0.95);

        Assert.Equal(-2.459885763276983, paired.Lower, precision: 11);
        Assert.Equal(-0.7001142367230175, paired.Upper, precision: 11);
    }

    [Fact]
    public void ForDifference_WhenTheSecondGroupMovesToAnEnd_HasThePValueOfWelchT()
    {
        // moved by an end of the interval, the groups differ just enough for a p-value of 1 - confidence
        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var confidence = 0.5 + 0.49 * random.NextDouble();
            var first = Normal.FromStandardDeviation(1e6, 1).Sample(random, 2 + random.Next(10));
            var second = Normal.FromStandardDeviation(1e6, 5).Sample(random, 2 + random.Next(10));
            var interval = ConfidenceInterval.ForDifferenceOfMeans(first, second, confidence);

            double[] moved = [.. second.Select(value => value + interval.Lower)];

            Assert.Equal(1 - confidence, HypothesisTest.WelchT(first, moved).PValue, 1e-7);
        }
    }

    [Fact]
    public void ForDifference_WhenTheSmallerGroupVariesMore_ContainsTheDifferenceAsOftenAsItSays()
    {
        const int Samples = 10_000;
        var random = new Random(1);

        var hits = 0;
        for (var i = 0; i < Samples; i++)
        {
            var first = Normal.FromStandardDeviation(10, 1).Sample(random, 20);
            var second = Normal.FromStandardDeviation(7, 3).Sample(random, 10);
            var interval = ConfidenceInterval.ForDifferenceOfMeans(first, second, 0.95);
            if (interval.Lower <= 3 && 3 <= interval.Upper) hits++;
        }

        // with one variance for both, as in PooledT, only about 0.85 would contain it
        AssertShare(0.95, hits, Samples);
    }

    [Fact]
    public void ForDifference_WhenTheGroupsAreWrong_ThrowsNamingThem()
    {
        double[] good = [1, 2];

        Assert.Throws<ArgumentException>("first", () => ConfidenceInterval.ForDifferenceOfMeans([5], good, 0.95));
        Assert.Throws<ArgumentException>("second", () => ConfidenceInterval.ForDifferenceOfMeans(good, [5], 0.95));
        Assert.Throws<ArgumentException>(
            "second", () => ConfidenceInterval.ForDifferenceOfMeans(good, [5, double.NaN], 0.95));
        Assert.Throws<ArgumentOutOfRangeException>(
            "confidence", () => ConfidenceInterval.ForDifferenceOfMeans(good, good, 95));
        Assert.Throws<CalculationException>(() => ConfidenceInterval.ForDifferenceOfMeans([1, 1], [2, 2], 0.95));
    }

    [Fact]
    public void ForProportion_WhenThereAreNoSuccesses_ReturnsExpectedValues()
    {
        // 10 failures in a row have a probability of (1 - p)^10, which is 2.5% at p = 1 - 0.025^(1 / 10) = 0.31
        var none = ConfidenceInterval.ForProportion(successes: 0, trials: 10, confidence: 0.95);
        var all = ConfidenceInterval.ForProportion(successes: 10, trials: 10, confidence: 0.95);

        Assert.Equal(0, none.Lower);
        Assert.Equal(1 - Math.Pow(0.025, 0.1), none.Upper, precision: 12);
        Assert.Equal(Math.Pow(0.025, 0.1), all.Lower, precision: 12);
        Assert.Equal(1, all.Upper);
    }

    [Theory]
    [InlineData(7, 50, 0.95, 0.05819170033997342, 0.26739600249700846)] // from the documentation of SciPy's binomtest
    [InlineData(9, 10, 0.9, 0.6058366975634952, 0.9948838031081763)] // from scipy.stats.binomtest, as are these
    [InlineData(500_000_000, 1_000_000_000, 0.95, 0.49996900974839414, 0.5000309902516058)]
    [InlineData(0, 2_147_483_647, 0.95, 0, 1.7177683546503e-9)]
    public void ForProportion_WhenGivenSciPysExamples_AgreesWithSciPy(
        int successes, int trials, double confidence, double lower, double upper)
    {
        var interval = ConfidenceInterval.ForProportion(successes, trials, confidence);

        Assert.Equal(lower, interval.Lower, precision: 11);
        Assert.Equal(upper, interval.Upper, precision: 11);
        Assert.Equal(confidence, interval.Confidence);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(20)]
    [InlineData(100)]
    public void ForProportion_WhateverTheShare_ContainsItAtLeastAsOftenAsTheConfidenceSays(int trials)
    {
        ConfidenceInterval[] intervals = [.. Enumerable.Range(0, trials + 1)
            .Select(successes => ConfidenceInterval.ForProportion(successes, trials, confidence: 0.95))];

        for (var share = 0.001; share < 1; share += 0.007)
        {
            // add up the probability of every count whose interval contains the share
            var counts = new Binomial(trials, share);
            var contains = Enumerable.Range(0, trials + 1)
                .Where(count => intervals[count].Lower <= share && share <= intervals[count].Upper)
                .Sum(counts.Probability);

            Assert.InRange(contains, 0.95, 1 + 1e-9);
        }
    }

    [Fact]
    public void ForProportion_WhenTheCountsAreWrong_ThrowsNamingThem()
    {
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => ConfidenceInterval.ForProportion(0, 0, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("successes", () => ConfidenceInterval.ForProportion(-1, 5, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("successes", () => ConfidenceInterval.ForProportion(6, 5, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => ConfidenceInterval.ForProportion(2, 5, 95));
    }
}
