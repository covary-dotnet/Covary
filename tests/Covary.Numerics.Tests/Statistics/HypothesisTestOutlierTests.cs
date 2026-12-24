using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestOutlierTests
{
    [Fact]
    public void Grubbs_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the mean is 4 and the variance (9 + 1 + 16) / 2 = 13, so 8 is 4 / root(13) deviations away
        var result = HypothesisTest.Grubbs([1, 3, 8]);

        // the others have a mean of 2 and a variance of 2, so t = (8 - 2) / root(2 * (1 + 1 / 2)) = 2 * root(3)
        // with 1 degree of freedom, the area between -t and t is 2 * atan(t) / pi, and any of the 3 could be furthest
        Assert.Equal(4 / Math.Sqrt(13), result.Statistic, precision: 14);
        Assert.Equal(3 * (1 - 2 * Math.Atan(2 * Math.Sqrt(3)) / Math.PI), result.PValue, precision: 14);
    }

    [Fact]
    public void Grubbs_WhenGivenNistsExample_AgreesWithTheHandbook()
    {
        // readings of a mass spectrometer, from the NIST/SEMATECH e-Handbook of Statistical Methods, which has
        // G = 2.4687. The p-value is from the textbook formula with G, worked out to 40 digits in Python's mpmath
        double[] readings = [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57];

        var result = HypothesisTest.Grubbs(readings);

        Assert.Equal(2.4687, result.Statistic, tolerance: 1e-4);
        Assert.Equal(3.00263868207083747e-7, result.PValue, 1e-18);
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(-1, 0)]
    [InlineData(1, 1e6)]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    [InlineData(1, 1.79e15)] // microseconds since 1970, where doubles are 0.25 apart
    public void Grubbs_WhenUnitsChange_GivesTheSameAnswer(double scale, double offset)
    {
        // 1 to 20 and 1000. From mpmath, as above. A p-value this small would show any digits that cancel
        double[] values = [1000, .. Enumerable.Range(1, 20)];

        var result = HypothesisTest.Grubbs([.. values.Select(value => scale * value + offset)]);

        Assert.Equal(4.36280242121521835, result.Statistic, precision: 12);
        Assert.Equal(4.80256648201435250e-30, result.PValue, 1e-42);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1.79e15)]
    [InlineData(-1.79e15)]
    public void Grubbs_WhenTheMeanHasToRound_StillMeasuresFromIt(double start)
    {
        // the mean is 31 / 3 and the squares of the distances add up to 1732 - 62^2 / 6 = 3274 / 3
        var result = HypothesisTest.Grubbs([start + 1, start + 4, start + 9, start + 3, start + 5, start + 40]);

        Assert.Equal(89 / 3.0 / Math.Sqrt(3274 / 15.0), result.Statistic, precision: 13);

        // the others have a mean of 4.4 and a variance of 35.2 / 4 = 8.8, so t = 35.6 / root(8.8 * 6 / 5)
        // with 4 degrees of freedom, the area between -t and t is (3 * s - s^3) / 2 for s = t / root(4 + t^2)
        var t = 35.6 / Math.Sqrt(8.8 * 6 / 5);
        var s = t / Math.Sqrt(4 + t * t);
        Assert.Equal(6 * (1 - (3 * s - s * s * s) / 2), result.PValue, precision: 13);
    }

    [Fact]
    public void Grubbs_WhenRoundingTheMeanWouldPickAnotherValue_PicksTheFurthest()
    {
        // the mean is 5.1, so 0 is the furthest. Doubles are 0.25 apart there, and from 5 the 10 would be as far
        // the second is the mirror image. The squares add up to 399 - 51^2 / 10 = 138.9
        const double Start = 2.25e15;
        double[][] samples = [[10, 0, 1, 1, 2, 9, 9, 5, 5, 9], [0, 10, 9, 9, 8, 1, 1, 5, 5, 1]];

        foreach (var values in samples)
        {
            var result = HypothesisTest.Grubbs([.. values.Select(value => Start + value)]);

            Assert.Equal(5.1 / Math.Sqrt(138.9 / 9), result.Statistic, precision: 13);
        }
    }

    [Theory]
    [InlineData(4)]
    [InlineData(20)]
    public void Grubbs_WhenAllValuesAreNormal_GivesASmallPValueAsOftenAsItSays(int count)
    {
        const int Samples = 10_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var small = 0;
        for (var i = 0; i < Samples; i++)
        {
            if (HypothesisTest.Grubbs(normal.Sample(random, count)).PValue <= 0.05) small++;
        }

        AssertShare(0.05, small, Samples);
    }

    [Fact]
    public void Grubbs_WhenNoValueStandsOut_GivesAPValueOfOne()
    {
        Assert.Equal(1, HypothesisTest.Grubbs([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).PValue);
    }

    [Fact]
    public void Grubbs_WhenTheOtherValuesDoNotVary_Throws()
    {
        // 0.1 + 0.2 and 0.3 differ only by rounding
        var error = Assert.Throws<CalculationException>(() => HypothesisTest.Grubbs([0.3, 0.4, 0.1 + 0.2, 0.3]));

        Assert.Contains("All values but 0.4 are the same", error.Message);
        Assert.Throws<CalculationException>(() => HypothesisTest.Grubbs([5, 5, 5]));
    }

    [Fact]
    public void Grubbs_WhenValuesAreInvalid_Throws()
    {
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.Grubbs([]));
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.Grubbs([1, 2]));
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.Grubbs([1, 2, double.NaN]));
    }
}
