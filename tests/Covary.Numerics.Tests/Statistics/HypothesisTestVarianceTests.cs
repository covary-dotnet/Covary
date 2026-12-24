using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestVarianceTests
{
    [Fact]
    public void OneSampleVariance_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the squared distances from the mean add up to 1 + 0 + 1 = 2, and 2 / 0.5 = 4
        var result = HypothesisTest.OneSampleVariance([1, 2, 3], variance: 0.5);

        // with 2 degrees of freedom, the area above x is exp(-x / 2), and that is the smaller tail
        Assert.Equal(4, result.Statistic, precision: 12);
        Assert.Equal(2 * Math.Exp(-2), result.PValue, precision: 12);
        Assert.Equal(2, result.NullDistribution.DegreesOfFreedom);
    }

    [Fact]
    public void OneSampleVariance_WhenTheSampleVariesLess_DoublesTheLowerTail()
    {
        double[] values = [.. Enumerable.Range(1, 20)];

        var result = HypothesisTest.OneSampleVariance(values, variance: 100);

        // the sum of squares is 20 * (20^2 - 1) / 12 = 665. The p-value is twice chi2.cdf(6.65, 19) in SciPy
        Assert.Equal(6.65, result.Statistic, precision: 12);
        Assert.Equal(0.008282172434664786, result.PValue, precision: 12);
    }

    [Fact]
    public void OneSampleVariance_WhenThePopulationIsNormal_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        const int Samples = 5_000;
        var population = Normal.FromVariance(5, 4);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            pValues[i] = HypothesisTest.OneSampleVariance(population.Sample(random, 6), variance: 4).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void Levene_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the distances from the medians 3 and 6 are 2 1 0 1 2 and 6 3 0 3 6, with means of 1.2 and 3.6
        // between: 5 * 1.2^2 + 5 * 1.2^2 = 14.4, with 1 degree of freedom. Within: 2.8 + 25.2 = 28, with 8
        var result = HypothesisTest.Levene([[1, 2, 3, 4, 5], [0, 3, 6, 9, 12]]);

        Assert.Equal(14.4 / 3.5, result.Statistic, precision: 12);

        // with 1 degree of freedom on top, F is the square of a StudentT
        Assert.Equal(2 * new StudentT(8).ProbabilityAbove(Math.Sqrt(14.4 / 3.5)), result.PValue, precision: 12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e10)]
    [InlineData(1.79e15)] // doubles are 0.25 apart there, so a median of 6.125 has to round
    public void Levene_WhenAConstantIsAdded_GivesTheSameAnswer(double start)
    {
        // all are times 1.75, which leaves F as it is
        // the distances from the medians 3.5 and 6 are 2.5 1.5 0.5 0.5 1.5 2.5 and 6 3 0 3 6, with means 1.5 and 3.6
        // within: 4 + 25.2 = 29.2, with 9 degrees of freedom. Between: 6 * 5 / (6 + 5) * 2.1^2, with 1
        double[] first = [1, 2, 3, 4, 5, 6];
        double[] second = [0, 3, 6, 9, 12];
        var result = HypothesisTest.Levene(
            [[.. first.Select(value => start + 1.75 * value)], [.. second.Select(value => start + 1.75 * value)]]);

        Assert.Equal(30 / 11.0 * 2.1 * 2.1 / (29.2 / 9), result.Statistic, precision: 12);
    }

    [Fact]
    public void Levene_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        // from the documentation of scipy.stats.levene
        var result = HypothesisTest.Levene([
            [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99],
            [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05],
            [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98]]);

        Assert.Equal(7.584952754501659, result.Statistic, precision: 11);
        Assert.Equal(0.002431505967249681, result.PValue, precision: 12);
    }

    [Fact]
    public void Levene_WhenThePopulationsAreNotNormal_IsStillRightAboutHowOften()
    {
        // an F test of the variances would have a p-value of 0.05 or less in about 30% of these samples
        const int Samples = 2_000;
        var waits = new Exponential(1);
        var random = new Random(1);

        var small = 0;
        for (var i = 0; i < Samples; i++)
        {
            var result = HypothesisTest.Levene([waits.Sample(random, 50), waits.Sample(random, 50)]);
            if (result.PValue <= 0.05) small++;
        }

        AssertShare(0.05, small, Samples);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void VarianceTests_WhenTheUnitsChange_GiveTheSameAnswer(double unit)
    {
        double[] first = [1, 2, 3, 4, 7];
        double[] second = [0, 3, 6, 9, 13];
        double[] scaledFirst = [.. first.Select(value => value * unit)];
        double[] scaledSecond = [.. second.Select(value => value * unit)];

        Assert.Equal(
            HypothesisTest.OneSampleVariance(first, 2).PValue,
            HypothesisTest.OneSampleVariance(scaledFirst, 2 * unit * unit).PValue, precision: 12);
        Assert.Equal(
            HypothesisTest.Levene([first, second]).PValue,
            HypothesisTest.Levene([scaledFirst, scaledSecond]).PValue, precision: 12);
    }

    [Fact]
    public void VarianceTests_WhenNothingVaries_Throw()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Throws<CalculationException>(() => HypothesisTest.OneSampleVariance([0.1 + 0.2, 0.3, 0.3], 1));
        Assert.Throws<CalculationException>(() => HypothesisTest.Levene([[0.1 + 0.2, 0.3, 0.3], [2, 2, 2]]));

        // every distance from the median is 1 in the first group and 2 in the second, so nothing varies within them
        var exception = Assert.Throws<CalculationException>(
            () => HypothesisTest.Levene([[-1, -1, 1, 1], [-2, -2, 2, 2]]));
        Assert.Contains("distances from the medians", exception.Message);
    }

    [Fact]
    public void VarianceTests_WhenTheValuesAreWrong_ThrowNamingThem()
    {
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.OneSampleVariance([1], 1));
        Assert.Throws<ArgumentOutOfRangeException>("variance", () => HypothesisTest.OneSampleVariance([1, 2], 0));
        Assert.Throws<ArgumentException>("groups", () => HypothesisTest.Levene([[1, 2, 3]]));
        Assert.Throws<ArgumentException>("groups[1]", () => HypothesisTest.Levene([[1, 2, 3], [1, 2]]));
        Assert.Throws<ArgumentException>("groups[0]", () => HypothesisTest.Levene([[1, 2, double.NaN], [1, 2, 3]]));
    }
}
