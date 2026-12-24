using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using Covary.Numerics.Tests.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestShapeTests
{
    private static readonly Func<double, double> Uniform = new Uniform(0, 1).CumulativeProbability;

    [Fact]
    public void KolmogorovSmirnov_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // both values are at most 0.2, and only 20% of the distribution is, so D = 1 - 0.2
        var result = HypothesisTest.KolmogorovSmirnov([0.2, 0.1], Uniform);

        // two uniform values are that far out if both are below 0.2, or both above 0.8
        Assert.Equal(0.8, result.Statistic, precision: 14);
        Assert.Equal(0.2 * 0.2 + 0.2 * 0.2, result.PValue, precision: 14);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenThePValueIsTiny_KeepsItsDigits()
    {
        // ten values at most 0.01, as in the worked example. 1 minus the chance of staying close would give 0
        double[] values = [.. Enumerable.Range(1, 10).Select(i => i / 1000.0)];

        var expected = 2 * Math.Pow(0.01, 10);
        Assert.Equal(expected, HypothesisTest.KolmogorovSmirnov(values, Uniform).PValue, expected * 1e-11);
    }

    [Theory]
    [InlineData(100, 1.3, 0.10124094860421223, 0.2402206539074721)]
    [InlineData(300, 1.2, 0.068646250932881388, 0.11291791291109999)]
    public void KolmogorovSmirnov_WhenThereAreManyValues_IsExact(
        int count, double power, double statistic, double pValue)
    {
        var result = HypothesisTest.KolmogorovSmirnov(PowersOfEvenlySpaced(count, power), Uniform);

        // from the matrix method of Marsaglia, Tsang and Wang (2003), worked out to 40 digits in Python's mpmath
        Assert.Equal(statistic, result.Statistic, precision: 12);
        Assert.Equal(pValue, result.PValue, precision: 12);
    }

    [Theory]
    [InlineData(1.05, 0.018047118224710668, 0.0760765017514502)]
    [InlineData(1.015, 0.005577163730488943, 0.9975122356353135)]
    public void KolmogorovSmirnov_WhenThereAreTooManyValuesToBeExact_IsCloseToSciPy(
        double power, double statistic, double pValue)
    {
        // from scipy.stats.kstest
        var values = PowersOfEvenlySpaced(5_000, power);
        var result = HypothesisTest.KolmogorovSmirnov(values, Uniform);

        Assert.Equal(statistic, result.Statistic, precision: 12);
        Assert.Equal(pValue, result.PValue, 5e-4);
        Assert.Equal(PValueMethod.Asymptotic, result.Method);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenAskedForAMethod_UsesIt()
    {
        // 1.358 is the 5% point in the tables of Stephens (1970), for (root(n) + 0.12 + 0.11 / root(n)) * D
        // 100 values at (i + 0.5) / 100 + 0.12904 are off by D = 0.12904 + 0.005 = 1.358 / 10.131
        double[] shifted = [.. Enumerable.Range(0, 100).Select(i => (i + 0.5) / 100 + 0.12904)];
        var result = HypothesisTest.KolmogorovSmirnov(shifted, Clamp, PValueMethod.Asymptotic);
        Assert.Equal(0.13404, result.Statistic, precision: 12);
        Assert.Equal(0.05, result.PValue, 1e-4);
        Assert.Equal(PValueMethod.Asymptotic, result.Method);
        Assert.Equal(PValueMethod.Exact, HypothesisTest.KolmogorovSmirnov(shifted, Clamp).Method);

        var many = PowersOfEvenlySpaced(1_500, 1);
        Assert.Equal(PValueMethod.Asymptotic, HypothesisTest.KolmogorovSmirnov(many, Uniform).Method);
        Assert.Equal(
            PValueMethod.Exact, HypothesisTest.KolmogorovSmirnov(many, Uniform, PValueMethod.Exact).Method);

        static double Clamp(double x) => Math.Min(x, 1);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheMethodCannotBeDone_Throws()
    {
        double[] values = PowersOfEvenlySpaced(5_001, 1);
        double[] large = new double[40_000];

        var error = Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.KolmogorovSmirnov(values, Uniform, PValueMethod.Exact));
        Assert.Contains("5001 values would take too long", error.Message);
        Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.KolmogorovSmirnov(large, large, PValueMethod.Exact));
        Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.KolmogorovSmirnov([0.5], Uniform, PValueMethod.Permutation));
        Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.KolmogorovSmirnov([1], [2], PValueMethod.Permutation));
    }

    [Fact]
    public void KolmogorovSmirnov_WhenValuesComeFromTheDistribution_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        const int Samples = 2_000;
        var population = Normal.FromVariance(5, 4);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            pValues[i] = HypothesisTest.KolmogorovSmirnov(
                population.Sample(random, 10), population.CumulativeProbability).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenGivenADensity_Throws()
    {
        // the density rises to the mean and falls after it
        var exception = Assert.Throws<ArgumentException>(
            "cumulativeProbability",
            () => HypothesisTest.KolmogorovSmirnov([-1, 0, 2], Normal.FromVariance(0, 1).Density));

        Assert.Contains("It may be a density", exception.Message);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void KolmogorovSmirnov_WhenAProbabilityIsImpossible_Throws(double bad)
    {
        Assert.Throws<ArgumentException>(
            "cumulativeProbability", () => HypothesisTest.KolmogorovSmirnov([1, 2], _ => bad));
    }

    [Fact]
    public void KolmogorovSmirnov_WhenAProbabilityIsRoundedAboveOne_AcceptsIt()
    {
        // D is 1 - 0.5, and two values are that far out if both are below a half or both above
        var result = HypothesisTest.KolmogorovSmirnov([0.5, 2], x => x < 1 ? x : 1.0000000000000002);

        Assert.Equal(0.5, result.Statistic, precision: 12);
        Assert.Equal(0.5, result.PValue, precision: 12);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5_000)]
    public void KolmogorovSmirnov_WhenGroupsAreEqual_ReturnsOne(int count)
    {
        var values = PowersOfEvenlySpaced(count, 1);

        Assert.Equal(
            new NonparametricTestResult(0, 1, PValueMethod.Asymptotic),
            HypothesisTest.KolmogorovSmirnov(values, values, PValueMethod.Asymptotic));
    }

    [Fact]
    public void KolmogorovSmirnov_WhenGivenTwoSeparateGroups_CountsEverySplit()
    {
        // no value of the first is above one of the second. Of the 20 splits of 6 values, 2 are like that
        var result = HypothesisTest.KolmogorovSmirnov([1, 2, 3], [4, 5, 6]);

        Assert.Equal(1, result.Statistic);
        Assert.Equal(2 / 20.0, result.PValue, precision: 14);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheGroupsHaveTies_AgreesWithR()
    {
        // the example of ties in the documentation of R's ks.test
        var result = HypothesisTest.KolmogorovSmirnov([1, 2, 2, 3, 3], [1, 2, 3, 3, 4, 5, 6]);

        Assert.Equal(3 / 7.0, result.Statistic, precision: 14);
        Assert.Equal(8 / 33.0, result.PValue, precision: 14);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheGroupsAreLarge_CountsUnlessAskedNotTo()
    {
        var first = PowersOfEvenlySpaced(5_000, 1);
        var second = PowersOfEvenlySpaced(5_000, 1.05);

        // by reflecting the paths that stray 90 or more: 2 * sum_k((-1)^(k - 1) * (10000 choose 5000 - 90 * k))
        // / (10000 choose 5000), from whole numbers in Python
        var exact = HypothesisTest.KolmogorovSmirnov(first, second);
        Assert.Equal(0.018, exact.Statistic, precision: 14);
        Assert.Equal(0.39276250632940524, exact.PValue, precision: 12);
        Assert.Equal(PValueMethod.Exact, exact.Method);

        // from scipy.stats.ks_2samp with method="asymp"
        var asymptotic = HypothesisTest.KolmogorovSmirnov(first, second, PValueMethod.Asymptotic);
        Assert.Equal(0.38816687384835835, asymptotic.PValue, 0.01 * 0.388);
        Assert.Equal(PValueMethod.Asymptotic, asymptotic.Method);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenLargeGroupsHaveOnlyTwoValues_AgreesWithTheHypergeometric()
    {
        // 2,000 of 4,000 ones against 2,120, so D = 120 / 4,000. If the 4,120 ones fall at random, the first group has
        // as far from half of them as here in a share that Python added up from whole numbers. The asymptotic is 0.054
        double[] first = [.. Enumerable.Range(0, 4_000).Select(i => i < 2_000 ? 1.0 : 0)];
        double[] second = [.. Enumerable.Range(0, 4_000).Select(i => i < 2_120 ? 1.0 : 0)];

        Assert.Equal(0.0077611315509163925, HypothesisTest.KolmogorovSmirnov(first, second).PValue, precision: 12);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenOneGroupIsHuge_TreatsItAsTheDistribution()
    {
        double[] few = [0.1, 0.13, 0.15, 0.17, 0.2, 0.3, 0.35, 0.4, 0.6, 0.7];

        var result = HypothesisTest.KolmogorovSmirnov(
            few, PowersOfEvenlySpaced(1_000_001, 1), PValueMethod.Asymptotic);

        Assert.Equal(HypothesisTest.KolmogorovSmirnov(few, Uniform).PValue, result.PValue, precision: 5);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenOnlyTheSpreadDiffers_NoticesWhatATestOfMeansCannot()
    {
        double[] narrow = [.. Enumerable.Range(-20, 41).Select(i => i / 10.0)];
        double[] wide = [.. narrow.Select(value => 10 * value + 0.01)];

        Assert.True(HypothesisTest.KolmogorovSmirnov(narrow, wide).PValue < 0.001);
        Assert.True(HypothesisTest.MannWhitney(narrow, wide).PValue > 0.9);
        Assert.True(HypothesisTest.WelchT(narrow, wide).PValue > 0.9);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheGroupsComeFromOnePopulation_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // with 30 values in each group, D is a multiple of 1/30, so choose sizes that give many different D
        const int Samples = 2_000;
        var waits = new Exponential(1);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            pValues[i] = HypothesisTest.KolmogorovSmirnov(waits.Sample(random, 29), waits.Sample(random, 31)).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheGroupsAreSwappedOrEqual_AgreesWithItself()
    {
        double[] first = [1, 3, 8, 8];
        double[] second = [2, 9, 11, 14, 15];

        Assert.Equal(
            HypothesisTest.KolmogorovSmirnov(first, second), HypothesisTest.KolmogorovSmirnov(second, first));
        Assert.Equal(
            new NonparametricTestResult(0, 1, PValueMethod.Exact), HypothesisTest.KolmogorovSmirnov(first, first));
    }

    [Fact]
    public void KolmogorovSmirnov_WhenGivenAFit_FitsEveryDrawToo()
    {
        const int Draws = 9_999;
        double[] values = [1, 2, 2, 3, 3, 4, 4, 5, 20, 30];

        var result = HypothesisTest.KolmogorovSmirnov(values, Gamma.Fit, new Random(1), Draws);

        // from the same test written in NumPy, with 400,000 draws
        Assert.Equal(0.31148045674048064, result.Statistic, precision: 12);
        AssertMean(0.01275, result.PValue, 0.01275 * (1 - 0.01275), Draws);

        // the mistake that this prevents gives 0.23, as scipy.stats.kstest does with the fitted gamma
        var mistake = HypothesisTest.KolmogorovSmirnov(values, Gamma.Fit(values).CumulativeProbability);
        Assert.Equal(0.232752957418305, mistake.PValue, precision: 10);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheKindIsRight_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        const int Samples = 300;
        var population = new Laplace(5, 2);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            pValues[i] = HypothesisTest.KolmogorovSmirnov(
                population.Sample(random, 10), Laplace.Fit, random, draws: 99).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheDistributionIsNotFromTheLibrary_TellsItFromAnotherShape()
    {
        var random = new Random(1);
        var own = new RaisedCosine(5, 2).Sample(random, 40);
        var other = new Exponential(1).Sample(random, 40);

        Assert.InRange(
            HypothesisTest.KolmogorovSmirnov(own, RaisedCosine.Fit, random, draws: 99).PValue, 0.05, 1);
        Assert.InRange(
            HypothesisTest.KolmogorovSmirnov(other, RaisedCosine.Fit, random, draws: 99).PValue, 0, 0.05);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenADrawCannotBeFitted_DoesNotBlameTheValues()
    {
        // some draws of three vary far less than these values do, and Gamma.Fit refuses them
        var error = Assert.Throws<CalculationException>(
            () => HypothesisTest.KolmogorovSmirnov([99, 100, 101], Gamma.Fit, new Random(1)));

        Assert.StartsWith("A random draw from the fitted distribution cannot be fitted", error.Message);
        Assert.IsType<CalculationException>(error.InnerException);
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheFitDividesByNMinusOne_IsTheLillieforsTestOfSciPy()
    {
        const int Draws = 9_999;

        var result = HypothesisTest.KolmogorovSmirnov(
            QuantilesOfAnExponential(20),
            values => Normal.FromVariance(values.Mean(), values.SampleVariance()),
            new Random(1),
            Draws);

        // from scipy.stats.goodness_of_fit with 100,000 draws. KolmogorovSmirnov with the same fit would give 0.66
        Assert.Equal(0.1563739617447556, result.Statistic, precision: 12);
        AssertMean(0.2184, result.PValue, 0.2184 * (1 - 0.2184), Draws);
    }

    [Fact]
    public void ShapeTests_WhenValuesDoNotVary_Throw()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        double[] values = [0.1 + 0.2, 0.3, 0.3];

        Assert.Throws<CalculationException>(() => HypothesisTest.KolmogorovSmirnov(values, Normal.Fit, new Random(1)));
        Assert.Throws<CalculationException>(() => HypothesisTest.ShapiroWilk(values, new Random(1)));
    }

    [Fact]
    public void ShapiroWilk_WhenThereAreThreeValues_MatchesHandWorkedValues()
    {
        // the weights are -1, 0 and 1, divided by root(2). The mean is 7/3, and the squared distances from it add up to
        // 14/3, so W = (4 - 1)^2 / 2 / (14/3) = 27/28
        const int Draws = 9_999;
        var result = HypothesisTest.ShapiroWilk([1, 2, 4], new Random(1), Draws);

        Assert.Equal(27 / 28.0, result.Statistic, precision: 14);

        // without their mean and their size, 3 normal values are a random direction in a plane, so the p-value is a
        // share of a circle
        var expected = 6 / Math.PI * (Math.Asin(Math.Sqrt(27 / 28.0)) - Math.PI / 3);
        AssertMean(expected, result.PValue, expected * (1 - expected), Draws);
    }

    [Theory]
    [InlineData(4, 0.9327030779357269)]
    [InlineData(5, 0.9166371042481107)]
    [InlineData(6, 0.9052171394656754)]
    [InlineData(200, 0.8237525606738718)]
    [InlineData(5_000, 0.8163606774447828)]
    public void ShapiroWilk_WhenGivenSkewedValues_HasTheStatisticOfSciPy(int count, double expected)
    {
        var result = HypothesisTest.ShapiroWilk(QuantilesOfAnExponential(count), new Random(1), draws: 1);

        // from scipy.stats.shapiro
        Assert.Equal(expected, result.Statistic, precision: 12);
    }

    [Fact]
    public void ShapiroWilk_WhenGivenThePublishedExample_AgreesWithSciPyAndManyDraws()
    {
        // the weights of 11 men in pounds, from the paper of Shapiro and Wilk (1965)
        const int Draws = 9_999;
        double[] weights = [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236];

        var result = HypothesisTest.ShapiroWilk(weights, new Random(1), Draws);

        // W from scipy.stats.shapiro, which has an approximate p-value of 0.0067. This one is from 4 million draws in
        // Python with the same weights
        Assert.Equal(0.788814694835387, result.Statistic, precision: 12);
        AssertMean(0.0078035, result.PValue, 0.0078035 * (1 - 0.0078035), Draws);
    }

    [Theory]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    [InlineData(-1, 1000)]
    public void ShapiroWilk_WhenTheUnitsOrTheOrderChange_StaysTheSame(double scale, double shift)
    {
        double[] values = [3, 1, 4, 1, 5, 9, 2, 6];
        double[] changed = [.. values.Reverse().Select(value => shift + scale * value)];

        var expected = HypothesisTest.ShapiroWilk(values, new Random(1), draws: 99);
        var result = HypothesisTest.ShapiroWilk(changed, new Random(1), draws: 99);

        Assert.Equal(expected.Statistic, result.Statistic, precision: 12);
        Assert.Equal(expected.PValue, result.PValue);
        Assert.Equal([3, 1, 4, 1, 5, 9, 2, 6], values);
    }

    [Fact]
    public void ShapiroWilk_WhenThePopulationIsNormal_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        const int Samples = 300;
        var population = Normal.FromVariance(5, 4);
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            pValues[i] = HypothesisTest.ShapiroWilk(population.Sample(random, 10), random, draws: 99).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void ShapiroWilk_WhenThePopulationIsSkewed_NoticesItMoreOftenThanKolmogorovSmirnov()
    {
        const int Samples = 100;
        var population = new Exponential(1);
        var random = new Random(1);

        var (byShapiroWilk, byDistance) = (0, 0);
        for (var i = 0; i < Samples; i++)
        {
            var values = population.Sample(random, 20);
            if (HypothesisTest.ShapiroWilk(values, random, draws: 99).PValue <= 0.05) byShapiroWilk++;
            if (HypothesisTest.KolmogorovSmirnov(values, Normal.Fit, random, draws: 99).PValue <= 0.05) byDistance++;
        }

        // 84% and 58% of samples in Python
        Assert.InRange(byShapiroWilk - byDistance, 0.1 * Samples, 0.4 * Samples);
    }

    [Fact]
    public void ShapeTests_WhenTheValuesAreWrong_ThrowNamingThem()
    {
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.KolmogorovSmirnov([], Uniform));
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.KolmogorovSmirnov([double.NaN], Uniform));
        Assert.Throws<ArgumentException>("first", () => HypothesisTest.KolmogorovSmirnov([], [1]));
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.KolmogorovSmirnov([1], []));
        Assert.Throws<ArgumentException>(
            "values", () => HypothesisTest.KolmogorovSmirnov([1, 2], Normal.Fit, new Random(1)));
        Assert.Throws<ArgumentOutOfRangeException>(
            "draws", () => HypothesisTest.KolmogorovSmirnov([1, 2, 4], Normal.Fit, new Random(1), draws: 0));
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.ShapiroWilk([1, 2], new Random(1)));
        Assert.Throws<ArgumentException>("values", () => HypothesisTest.ShapiroWilk([1, 2, double.NaN], new Random(1)));
        Assert.Throws<ArgumentOutOfRangeException>(
            "draws", () => HypothesisTest.ShapiroWilk([1, 2, 4], new Random(1), draws: 0));
    }

    /// <summary>Evenly spaced quantiles of an exponential distribution, which is skewed.</summary>
    private static double[] QuantilesOfAnExponential(int count) =>
        [.. Enumerable.Range(0, count).Select(i => -Math.Log(1 - (i + 0.5) / count))];

    /// <summary>The middles of equal strips between 0 and 1, moved towards 0 by a power above 1.</summary>
    private static double[] PowersOfEvenlySpaced(int count, double power) =>
        [.. Enumerable.Range(0, count).Select(i => Math.Pow((i + 0.5) / count, power))];
}
