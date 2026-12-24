using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestCorrelationTests
{
    [Fact]
    public void Kendall_WhenGivenRsExample_AgreesWithR()
    {
        // the lightness of canned tuna by instrument and by panel, from Hollander and Wolfe (1973)
        // the documentation of R's cor.test prints T = 26, p-value = 0.1194 and tau = 0.4444444
        double[] lightness = [44.4, 45.9, 41.9, 53.3, 44.7, 44.1, 50.7, 45.2, 60.1];
        double[] panel = [2.6, 3.1, 2.5, 5.0, 3.6, 4.0, 5.2, 2.8, 3.8];

        var result = HypothesisTest.Kendall(lightness, panel, new Random(1));

        // 26 of the 36 pairs rise and 10 fall. SciPy has the other digits of the p-value
        Assert.Equal(16 / 36.0, result.Statistic, precision: 14);
        Assert.Equal(0.11943893298059964, result.PValue, precision: 14);
        Assert.Equal(PValueMethod.Exact, result.Method);

        // with exact = FALSE that page gives 0.04765 for one side, and z = 16 / root(9 * 8 * 23 / 18)
        var normal = HypothesisTest.Kendall(lightness, panel, new Random(1), method: PValueMethod.Asymptotic);
        Assert.Equal(0.0952928380234566, normal.PValue, precision: 12);
        Assert.Equal(PValueMethod.Asymptotic, normal.Method);

        var shuffled = HypothesisTest.Kendall(lightness, panel, new Random(1), method: PValueMethod.Permutation);
        Assert.Equal(0.1194, shuffled.PValue, 0.01);
        Assert.Equal(PValueMethod.Permutation, shuffled.Method);
    }

    [Fact]
    public void Kendall_WhenAskedForTheNormalCurveWithTies_AgreesWithSciPy()
    {
        // the example in the documentation of scipy.stats.kendalltau
        double[] x = [12, 2, 1, 12, 2];
        double[] y = [1, 4, 7, 1, 0];

        var result = HypothesisTest.Kendall(x, y, new Random(1), method: PValueMethod.Asymptotic);

        Assert.Equal(-0.47140452079103173, result.Statistic, precision: 14);
        Assert.Equal(0.2827454599327748, result.PValue, precision: 12);
        Assert.Equal(PValueMethod.Permutation, HypothesisTest.Kendall(x, y, new Random(1)).Method);
    }

    [Fact]
    public void Kendall_WhenThereAreTriplesInBoth_AgreesWithTheFormula()
    {
        // the score is 9, and its variance
        // (6 * 5 * 17 - 4 * 3 * 2 * 11) / 18 + 12 * 12 / (2 * 6 * 5) + 12 * 12 / (9 * 6 * 5 * 4) = 16.2
        double[] twoLevels = [0, 0, 0, 1, 1, 1];

        var result = HypothesisTest.Kendall(twoLevels, twoLevels, new Random(1), method: PValueMethod.Asymptotic);

        Assert.Equal(0.025347318677468266, result.PValue, precision: 12);
    }

    [Fact]
    public void Kendall_WhenTheExactCountCannotBeDone_Throws()
    {
        double[] many = [.. Enumerable.Range(0, 2_001)];

        var ties = Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.Kendall([1, 1, 2], [1, 2, 3], new Random(1), method: PValueMethod.Exact));
        Assert.Contains("x or y has ties", ties.Message);

        var size = Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.Kendall(many, many, new Random(1), method: PValueMethod.Exact));
        Assert.Contains("2001 points", size.Message);
    }

    [Fact]
    public void Kendall_WhenFivePointsHaveNoTies_CountsAllOrders()
    {
        // of the 120 orders of y, 1, 4 and 9 have 0, 1 and 2 inversions, and as many have 0, 1 and 2 pairs that rise
        double[] x = [1, 2, 3, 4, 5];

        Assert.Equal(2 / 120.0, HypothesisTest.Kendall(x, [1, 2, 3, 4, 5], new Random(1)).PValue, precision: 14);
        Assert.Equal(10 / 120.0, HypothesisTest.Kendall(x, [1, 2, 3, 5, 4], new Random(1)).PValue, precision: 14);
        Assert.Equal(28 / 120.0, HypothesisTest.Kendall(x, [2, 1, 3, 5, 4], new Random(1)).PValue, precision: 14);
        Assert.Equal(28 / 120.0, HypothesisTest.Kendall(x, [4, 5, 3, 1, 2], new Random(1)).PValue, precision: 14);

        // 5 pairs rise and 5 fall, which is the least surprising of all
        Assert.Equal(1, HypothesisTest.Kendall(x, [5, 1, 2, 4, 3], new Random(1)).PValue);
    }

    [Fact]
    public void Kendall_WhenThereAre500Points_KeepsTheDigitsOfATinyPValue()
    {
        // turn the first 201 of 500 rising values around, which makes 201 * 200 / 2 = 20,100 inversions
        double[] x = [.. Enumerable.Range(0, 500)];
        double[] y = [.. x.Select(value => value <= 200 ? 200 - value : value)];

        // twice the number of orders with up to 20,100 inversions / 500!, from exact whole numbers in Python
        var expected = 1.7333338063706694e-144;
        Assert.Equal(expected, HypothesisTest.Kendall(x, y, new Random(1)).PValue, expected * 1e-12);
    }

    [Fact]
    public void Kendall_WhenThereAreTies_AgreesWithCountingEveryOrder()
    {
        // of the 20 ways to choose the three points with y = 1, 2 are as extreme: those with x = 0, and with x = 1
        // the normal curve of SciPy and R gives 0.025
        double[] twoLevels = [0, 0, 0, 1, 1, 1];
        Assert.Equal(1, HypothesisTest.Kendall(twoLevels, twoLevels, new Random(1)).Statistic);
        Assert.Equal(2 / 20.0, HypothesisTest.Kendall(twoLevels, twoLevels, new Random(1)).PValue, 0.01);

        // all 40,320 orders of y, in Python, give 11 / 70, and the normal curve 0.111
        double[] x = [0, 0, 0, 1, 1, 1, 1, 2];
        double[] y = [0, 1, 2, 1, 1, 2, 2, 3];
        Assert.Equal(11 / 70.0, HypothesisTest.Kendall(x, y, new Random(1)).PValue, 0.01);
    }

    [Fact]
    public void Kendall_WhenManyPointsHaveOnlyTwoLevels_AgreesWithTheHypergeometric()
    {
        // 20 of 600 have x = 1, 20 have y = 1, and 3 have both, where 20 * 20 / 600 = 0.67 is expected
        // having none is not as far from that, so the p-value is that of 3 or more. The normal curve gives 0.0031
        double[] x = [.. Enumerable.Range(0, 600).Select(i => i < 20 ? 1 : 0)];
        double[] y = [.. Enumerable.Range(0, 600).Select(i => i is >= 17 and < 37 ? 1 : 0)];
        var both = new Hypergeometric(population: 600, successes: 20, sampleSize: 20);

        var result = HypothesisTest.Kendall(x, y, new Random(1), shuffles: 1_999);

        Assert.Equal(both.ProbabilityAbove(2), result.PValue, 0.01);
    }

    [Fact]
    public void Kendall_WhenThereAreMoreThan500Points_UsesTheNormalCurve()
    {
        double[] x = [.. Enumerable.Range(0, 501)];
        double[] y = [.. x.Select(value => value < 340 ? 339 - value : value)];

        // from scipy.stats.kendalltau with method='asymptotic'. The exact one, from whole numbers, is 0.00758
        var result = HypothesisTest.Kendall(x, y, new Random(1));
        Assert.Equal(0.007616857628334625, result.PValue, precision: 14);
        Assert.Equal(PValueMethod.Asymptotic, result.Method);

        var exact = HypothesisTest.Kendall(x, y, new Random(1), method: PValueMethod.Exact);
        Assert.Equal(0.00758, exact.PValue, 5e-6);
    }

    [Fact]
    public void Kendall_WhenThereIsNoAnswer_Throws()
    {
        Assert.Throws<CalculationException>(() => HypothesisTest.Kendall([1, 1, 1], [1, 2, 3], new Random(1)));
        Assert.Throws<ArgumentException>("y", () => HypothesisTest.Kendall([1, 2, 3], [1, 2], new Random(1)));
        Assert.Throws<ArgumentNullException>("random", () => HypothesisTest.Kendall([1, 2], [1, 2], null!));
        Assert.Throws<ArgumentOutOfRangeException>(
            "shuffles", () => HypothesisTest.Kendall([1, 2], [1, 2], new Random(1), shuffles: 0));
    }
}
