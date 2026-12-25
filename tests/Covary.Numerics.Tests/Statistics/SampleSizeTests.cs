using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class SampleSizeTests
{
    [Fact]
    public void ForProportion_WhenTheProportionIsZero_MatchesHandCalculation()
    {
        // with no successes in n trials, the upper end is 1 - 0.025^(1 / n)
        // that is 0.01 at n = log(0.025) / log(0.99) = 367.04, so 368 trials
        Assert.Equal(368, SampleSize.ForProportion(margin: 0.01, proportion: 0, confidence: 0.95));
        Assert.Equal(368, SampleSize.ForProportion(margin: 0.01, proportion: 1, confidence: 0.95));
    }

    [Theory]
    [InlineData(0.03, 0.5, 1_098)] // from a search with the beta distribution of SciPy, as are these
    [InlineData(0.01, 0.5, 9_701)]
    [InlineData(0.05, 0.3, 364)]
    [InlineData(0.005, 0.03, 5_209)]
    [InlineData(0.001, 0.001, 7_633)]
    public void ForProportion_WhenComparedWithSciPy_IsTheSame(double margin, double proportion, int expected)
    {
        Assert.Equal(expected, SampleSize.ForProportion(margin, proportion, confidence: 0.95));
    }

    [Fact]
    public void ForProportion_WhenThatManyAreAsked_TheIntervalEndsJustInsideTheMargin()
    {
        var visitors = SampleSize.ForProportion(margin: 0.005, proportion: 0.03, confidence: 0.99);

        var clicks = (int)Math.Round(0.03 * visitors);
        var interval = ConfidenceInterval.ForProportion(clicks, visitors, confidence: 0.99);

        // the clicks are rounded to a whole number, which moves the end a little
        Assert.Equal(0.035, interval.Upper, 1e-4);
        Assert.InRange(interval.Lower, 0.025, 0.03);
    }

    [Theory]
    [InlineData(10, 2.5, 64)] // the vignette of R's presize gives 63.8979
    [InlineData(10, 2, 99)] // from a search with Student's t of SciPy, as are these
    [InlineData(1, 1, 7)]
    [InlineData(1, 0.01, 38_418)]
    [InlineData(1, 100, 2)] // one value has no standard deviation, so it has no interval
    [InlineData(1e-100, 1e-100, 7)]
    [InlineData(1e100, 1e100, 7)]
    public void ForMean_WhenComparedWithRAndSciPy_IsTheSame(double standardDeviation, double margin, int expected)
    {
        Assert.Equal(expected, SampleSize.ForMean(margin, standardDeviation, confidence: 0.95));
    }

    [Fact]
    public void SampleSize_WhenItDoesNotFitInAnInt_Throws()
    {
        Assert.Throws<CalculationException>(() => SampleSize.ForProportion(1e-6, 0.5, 0.95));
        Assert.Throws<CalculationException>(() => SampleSize.ForMean(1e-6, 1, 0.95));
    }

    [Fact]
    public void SampleSize_WhenArgumentsAreWrong_ThrowsNamingThem()
    {
        // 3 in place of 0.03
        Assert.Throws<ArgumentOutOfRangeException>("margin", () => SampleSize.ForProportion(3, 0.5, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("margin", () => SampleSize.ForProportion(0, 0.5, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("proportion", () => SampleSize.ForProportion(0.03, 50, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("proportion", () => SampleSize.ForProportion(0.03, -0.1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>(
            "proportion", () => SampleSize.ForProportion(0.03, double.NaN, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => SampleSize.ForProportion(0.03, 0.5, 95));

        Assert.Throws<ArgumentOutOfRangeException>("margin", () => SampleSize.ForMean(0, 1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("standardDeviation", () => SampleSize.ForMean(1, 0, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => SampleSize.ForMean(1, 1, 95));
    }
}
