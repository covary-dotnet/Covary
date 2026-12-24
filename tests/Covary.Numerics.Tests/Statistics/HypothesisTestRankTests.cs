using System.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestRankTests
{
    [Fact]
    public void MannWhitney_WhenGivenWorkedExample_CountsEverySplit()
    {
        // 3 and 4 are above 1 and 2, and 6 is above all three, so U = 2 + 2 + 3 = 7
        var result = HypothesisTest.MannWhitney([3, 4, 6], [1, 2, 5]);

        // the ranks of the first add up to 13. Of the 20 ways to choose 3 of the ranks 1 to 6, the sums of
        // 4 5 6, 3 5 6, 2 5 6 and 3 4 6 are 13 or more, and those of their 4 mirror images are 8 or less
        Assert.Equal(7, result.Statistic);
        Assert.Equal(8 / 20.0, result.PValue, precision: 14);
    }

    [Fact]
    public void MannWhitney_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        // the ages at which men and women were diagnosed with diabetes, from the documentation of mannwhitneyu
        var result = HypothesisTest.MannWhitney([19, 22, 16, 29, 24], [20, 11, 17, 12]);

        Assert.Equal(17, result.Statistic);
        Assert.Equal(0.1111111111111111, result.PValue, precision: 14);
        Assert.Equal(PValueMethod.Exact, result.Method);

        // the same page prints this for method="asymptotic"
        result = HypothesisTest.MannWhitney([19, 22, 16, 29, 24], [20, 11, 17, 12], PValueMethod.Asymptotic);
        Assert.Equal(0.11134688653314041, result.PValue, precision: 12);
        Assert.Equal(PValueMethod.Asymptotic, result.Method);
    }

    [Fact]
    public void MannWhitney_WhenAFewValuesMeetThousands_IsExactOnlyIfAsked()
    {
        double[] few = [2490.5, 2491.5, 2492.5, 2493.5, 2494.5];
        double[] many = [.. Enumerable.Range(1, 2502)];

        // 12,460 of the 12,510 pairs are won. The splits with 50 or fewer lost pairs are the partitions of 0 to 50 into
        // at most 5 parts, which Python counted. The other is 2 * P(z > (6205 - 0.5) / root(5 * 2502 * 2508 / 12))
        var asked = HypothesisTest.MannWhitney(few, many, PValueMethod.Exact);
        var automatic = HypothesisTest.MannWhitney(few, many);

        Assert.Equal(1.09371113287067e-10, asked.PValue, 1e-22);
        Assert.Equal(PValueMethod.Exact, asked.Method);
        Assert.Equal(0.0001244873981831192, automatic.PValue, precision: 14);
        Assert.Equal(PValueMethod.Asymptotic, automatic.Method);
    }

    [Fact]
    public void MannWhitney_WhenThereAreTies_AgreesWithEverySplit()
    {
        var random = new Random(1);
        for (var repeat = 0; repeat < 50; repeat++)
        {
            double[] first = [.. Enumerable.Range(0, 3).Select(_ => random.Next(5))];
            double[] second = [.. Enumerable.Range(0, 5).Select(_ => random.Next(5))];
            double[] pooled = [.. first, .. second];

            // each bit of split says whether a value goes to the first group. Without a preference U is 15 / 2
            var distance = Math.Abs(CountWins(first, second) - 7.5);
            var splits = Enumerable.Range(0, 1 << 8).Where(split => BitOperations.PopCount((uint)split) == 3);
            var share = splits.Average(split =>
            {
                var wins = CountWins(
                    pooled.Where((_, i) => (split >> i & 1) == 1), pooled.Where((_, i) => (split >> i & 1) == 0));

                return Math.Abs(wins - 7.5) >= distance ? 1 : 0;
            });

            var result = HypothesisTest.MannWhitney(first, second);

            Assert.Equal(CountWins(first, second), result.Statistic);
            Assert.Equal(share, result.PValue, precision: 14);
        }

        static double CountWins(IEnumerable<double> first, IEnumerable<double> second) =>
            first.Sum(a => second.Sum(b => a > b ? 1 : a == b ? 0.5 : 0));
    }

    [Fact]
    public void MannWhitney_WhenThereAreTooManyPairsToCount_AgreesWithSciPy()
    {
        double[] first = [.. Enumerable.Range(0, 200).Select(i => (double)(i % 10))];
        double[] second = [.. Enumerable.Range(0, 200).Select(i => i % 10 + (i % 4 == 0 ? 1.0 : 0))];

        var result = HypothesisTest.MannWhitney(first, second);

        // from scipy.stats.mannwhitneyu, which uses the normal curve here too
        Assert.Equal(19000, result.Statistic);
        Assert.Equal(0.3844704272428936, result.PValue, precision: 12);
    }

    [Fact]
    public void MannWhitney_WhenThePairsAreMoreThanAnIntCanCount_AgreesWithSciPy()
    {
        // 50,000 * 50,000 = 2.5e9 pairs, and an int ends at 2.1e9
        double[] first = [.. Enumerable.Range(0, 50_000)];
        double[] second = [.. first.Select(value => value + 200.5)];

        var result = HypothesisTest.MannWhitney(first, second);

        // the value 201 is above one of second, 202 above two, and 49,999 above 49,799
        Assert.Equal(49_799 * 49_800.0 / 2, result.Statistic);
        Assert.Equal(0.02838292240370814, result.PValue, precision: 12);
    }

    [Fact]
    public void RankTests_WhenManyValuesAllPointOneWay_AreStillExact()
    {
        // two groups of 50 without any overlap. Only 2 of the (100 choose 50), about 1e29, splits do that
        double[] low = [.. Enumerable.Range(0, 50)];
        double[] high = [.. Enumerable.Range(50, 50)];
        var splits = 1.00891344545564193e29;
        Assert.Equal(2 / splits, HypothesisTest.MannWhitney(low, high).PValue, 1e-12 / splits);

        // 500 differences that are all positive, the most that it counts. Only 2 of the 2^500 choices of signs do that
        double[] differences = [.. Enumerable.Range(1, 500)];
        var choices = Math.Pow(2, 500);
        Assert.Equal(
            2 / choices, HypothesisTest.WilcoxonSignedRank(differences, new double[500]).PValue, 1e-12 / choices);
    }

    [Fact]
    public void MannWhitney_WhenAGroupHasOneValue_IsExactForAnyNumberOfOthers()
    {
        // the one value is above all the others, and 2 of its 20,001 possible places are that far out
        double[] others = [.. Enumerable.Range(0, 20_000)];

        Assert.Equal(2 / 20_001.0, HypothesisTest.MannWhitney([50_000], others).PValue, precision: 14);
        Assert.Equal(2 / 20_001.0, HypothesisTest.MannWhitney(others, [50_000]).PValue, precision: 14);
    }

    [Fact]
    public void MannWhitney_WhenMediansAreEqualButShapesAreNot_CanHaveATinyPValue()
    {
        // both have a median of 0, but the first has a long tail above it, and the second below
        // so 3 in 4 values of the first are above a value of the second
        double[] first = [0, .. Enumerable.Range(1, 20).SelectMany(i => new[] { -i, 100.0 * i })];
        double[] second = [.. first.Select(value => -value)];

        Assert.Equal(0, first.Median());
        Assert.Equal(0, second.Median());
        Assert.True(HypothesisTest.MannWhitney(first, second).PValue < 0.01);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(200)] // too many pairs to count
    public void MannWhitney_WhenEveryValueIsTheSame_ReturnsOne(int count)
    {
        var values = new double[count];

        Assert.Equal(1, HypothesisTest.MannWhitney(values, values).PValue);
    }

    [Fact]
    public void WilcoxonSignedRank_WhenGivenWorkedExample_CountsEverySign()
    {
        // the differences are 1, -2 and 3, so the positive ranks add up to 4
        // the 8 choices of signs give 0, 1, 2, 3, 3, 4, 5 and 6, with a mean of 3. All but the two 3s are as far away
        var result = HypothesisTest.WilcoxonSignedRank([11, 10, 13], [10, 12, 10]);

        Assert.Equal(4, result.Statistic);
        Assert.Equal(6 / 8.0, result.PValue, precision: 14);
    }

    [Fact]
    public void WilcoxonSignedRank_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        // the differences in height of corn plants, from the documentation of scipy.stats.wilcoxon
        double[] differences = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75];

        var result = HypothesisTest.WilcoxonSignedRank(differences, new double[15]);

        Assert.Equal(96, result.Statistic);
        Assert.Equal(0.041259765625, result.PValue, precision: 14);
    }

    [Fact]
    public void WilcoxonSignedRank_WhenDifferencesRoundDifferently_CountsThemAsTies()
    {
        // the differences are -0.025, 0.05, 0.05 and -0.05, but as doubles the last three all differ
        // they share the rank (2 + 3 + 4) / 3 = 3, so the positive ranks add up to 6
        var result = HypothesisTest.WilcoxonSignedRank([0.5, 0.825, 0.375, 0.5], [0.525, 0.775, 0.325, 0.55]);

        Assert.Equal(6, result.Statistic);
    }

    [Fact]
    public void PairedRankTests_WhenOnePairIsHuge_StillCountTheOthers()
    {
        // ten pairs fall by 1 to 10, and one rises by 1e20, such as a value that stands for a missing one
        double[] first = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1e20];
        double[] second = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 0];

        var sign = HypothesisTest.Sign(first, second);
        var wilcoxon = HypothesisTest.WilcoxonSignedRank(first, second);

        // 1 or fewer heads in 11 flips have a probability of (1 + 11) / 2048, and so have 10 or more
        Assert.Equal(1, sign.Statistic);
        Assert.Equal(24 / 2048.0, sign.PValue, precision: 14);

        // the huge pair has the last rank
        Assert.Equal(11, wilcoxon.Statistic);
    }

    [Fact]
    public void PairedRankTests_WhenThereAreTiesAndEqualPairs_AgreeWithEverySign()
    {
        var random = new Random(1);
        for (var repeat = 0; repeat < 50; repeat++)
        {
            // the first pair differs, so that there is always something to test
            double[] first = [5, .. Enumerable.Range(0, 7).Select(_ => random.Next(5))];
            double[] second = [1, .. Enumerable.Range(0, 7).Select(_ => random.Next(5))];
            double[] differences = [.. first.Zip(second, (a, b) => a - b).Where(difference => difference != 0)];

            var wilcoxon = HypothesisTest.WilcoxonSignedRank(first, second);
            var sign = HypothesisTest.Sign(first, second);

            // the rank of a size is the number of smaller ones, plus half of the ones like it, plus a half
            double[] ranks = [.. differences.Select(d => 0.5 + differences.Sum(
                other => Math.Abs(other) < Math.Abs(d) ? 1 : Math.Abs(other) == Math.Abs(d) ? 0.5 : 0))];
            Assert.Equal(ShareOfSigns(ranks, wilcoxon.Statistic), wilcoxon.PValue, precision: 14);
            Assert.Equal(ShareOfSigns([.. ranks.Select(_ => 1.0)], sign.Statistic), sign.PValue, precision: 12);
        }

        // each bit of signs says whether a weight counts
        static double ShareOfSigns(double[] weights, double observed)
        {
            var mean = weights.Sum() / 2;

            return Enumerable.Range(0, 1 << weights.Length).Average(signs =>
            {
                var sum = weights.Where((_, i) => (signs >> i & 1) == 1).Sum();

                return Math.Abs(sum - mean) >= Math.Abs(observed - mean) ? 1 : 0;
            });
        }
    }

    [Fact]
    public void WilcoxonSignedRank_WhenThereAreTooManyPairsToCount_AgreesWithSciPy()
    {
        double[] differences = [.. Enumerable.Range(1, 600).Select(i => i % 9 < 5 ? i : -(double)i)];

        var result = HypothesisTest.WilcoxonSignedRank(differences, new double[600]);

        // from scipy.stats.wilcoxon, with method="asymptotic" and correction=True
        Assert.Equal(100165, result.Statistic);
        Assert.Equal(0.018398771259196065, result.PValue, precision: 12);
    }

    [Fact]
    public void WilcoxonSignedRank_WhenAskedForAMethod_UsesIt()
    {
        // the heights from the documentation of scipy.stats.wilcoxon. Of the ranks, 24 are negative and 96 positive
        // so z = (96 - 60 - 0.5) / root(15 * 16 * 31 / 24)
        double[] heights = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75];
        var normal = HypothesisTest.WilcoxonSignedRank(heights, new double[15], PValueMethod.Asymptotic);
        Assert.Equal(0.0437723237630412, normal.PValue, precision: 12);
        Assert.Equal(PValueMethod.Asymptotic, normal.Method);

        // 1,023 differences that are all positive are 1 of 2^1023 choices of signs, and all negative another
        double[] differences = [.. Enumerable.Range(1, 1_023)];
        var expected = Math.Pow(2, -1022);
        var exact = HypothesisTest.WilcoxonSignedRank(differences, new double[1_023], PValueMethod.Exact);
        Assert.Equal(expected, exact.PValue, 1e-12 * expected);
        Assert.Equal(PValueMethod.Exact, exact.Method);
    }

    [Fact]
    public void RankTests_WhenTheMethodCannotBeDone_Throw()
    {
        double[] many = [.. Enumerable.Range(0, 1_024)];

        var error = Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.MannWhitney(many[..230], many[..240], PValueMethod.Exact));
        Assert.Contains("230 and 240 values would take too long", error.Message);

        // the first pair is equal, and does not count
        double[] shifted = [0, .. many[1..].Select(value => value + 1), 5];
        error = Assert.Throws<ArgumentException>(
            "method",
            () => HypothesisTest.WilcoxonSignedRank(shifted, [.. many, 1], PValueMethod.Exact));
        Assert.Contains("1024 differences", error.Message);

        Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.MannWhitney([1, 2], [3], PValueMethod.Permutation));
        Assert.Throws<ArgumentException>(
            "method", () => HypothesisTest.WilcoxonSignedRank([1, 2], [3, 5], PValueMethod.Permutation));
        Assert.Throws<ArgumentException>("method", () => HypothesisTest.MannWhitney([1, 2], [3], (PValueMethod)9));
    }

    [Fact]
    public void Sign_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // 8 of 10 differences are positive, and the equal pair does not count
        // 8, 9 or 10 heads in 10 flips have a probability of (45 + 10 + 1) / 1024, and so have 2, 1 or 0
        var result = HypothesisTest.Sign([2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);

        Assert.Equal(8, result.Statistic);
        Assert.Equal(112 / 1024.0, result.PValue, precision: 12);
    }

    [Fact]
    public void Sign_WhenMostPairsAreEqual_ComparesPositiveWithNegativeAndNotTheMedianWithZero()
    {
        // 15 differences are 0 and 10 are 1, so their median is 0, but none is negative
        double[] differences = [.. Enumerable.Repeat(0.0, 15), .. Enumerable.Repeat(1.0, 10)];

        // 10 heads in 10 flips, or none
        Assert.Equal(0, differences.Median());
        Assert.Equal(2 / 1024.0, HypothesisTest.Sign(differences, new double[25]).PValue, precision: 12);
    }

    [Fact]
    public void KruskalWallis_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the ranks are 2, 2, 2 | 5.5, 5.5, 5.5 | 5.5, 5.5 with a mean of 4.5, so the groups explain all of the spread
        // H is then its largest value, N - 1 = 7, as in the documentation of scipy.stats.kruskal
        const int Shuffles = 9_999;
        var result = HypothesisTest.KruskalWallis([[1, 1, 1], [2, 2, 2], [2, 2]], new Random(1), Shuffles);

        // there are 56 ways to place the three 1s, and in 2 of them they fill a group. SciPy's p-value is 0.030
        const double Exact = 2 / 56.0;
        Assert.Equal(7, result.Statistic, precision: 12);
        AssertMean(Exact, result.PValue, Exact * (1 - Exact), Shuffles);
    }

    [Fact]
    public void KruskalWallis_WhenGivenRsExample_AgreesWithEverySplit()
    {
        // how fast lungs clear dust, for healthy people and two diseases, from the documentation of R's kruskal.test
        const int Shuffles = 9_999;
        double[][] groups = [[2.9, 3.0, 2.5, 2.6, 3.2], [3.8, 2.7, 4.0, 2.4], [2.8, 3.4, 3.7, 2.2, 2.0]];

        var result = HypothesisTest.KruskalWallis(groups, new Random(1), Shuffles);

        // the ranks add up to 36, 36 and 33, so H = 12 / (14 * 15) * (36^2 / 5 + 36^2 / 4 + 33^2 / 5) - 3 * 15
        // a loop in Python found 179,294 of the 252,252 splits to be as extreme. Chi-squared would give 0.680
        const double Exact = 179_294 / 252_252.0;
        Assert.Equal(0.7714285714285714, result.Statistic, precision: 12);
        AssertMean(Exact, result.PValue, Exact * (1 - Exact), Shuffles);
    }

    [Fact]
    public void RankTests_WhenThePopulationsAreTheSame_HaveAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // an exponential distribution has a long tail. The difference of two of them is symmetric, but not normal
        const int Samples = 1_000;

        // few values have few possible p-values. With 10 in each group, one below 0.9 comes in only 85% of samples
        const int Count = 16;
        var waits = new Exponential(1);
        var random = new Random(1);

        var pValues = new double[3][];
        for (var test = 0; test < 3; test++) pValues[test] = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var first = waits.Sample(random, Count);
            var second = waits.Sample(random, Count);
            pValues[0][i] = HypothesisTest.MannWhitney(first, second).PValue;
            pValues[1][i] = HypothesisTest.WilcoxonSignedRank(first, second).PValue;
            pValues[2][i] = HypothesisTest.KruskalWallis([first[..5], first[5..], second], random, shuffles: 99).PValue;
        }

        Assert.All(pValues, AssertShareBelowEachLevel);
    }

    [Fact]
    public void RankTests_WhenValuesAreStretchedInOrder_GiveTheSameAnswer()
    {
        double[] first = [1.2, 3.4, 0.3, 2.2, 5.1];
        double[] second = [2.5, 4.4, 6.3, 7.0];
        double[] stretchedFirst = [.. first.Select(value => 1e-100 * Math.Exp(20 * value))];
        double[] stretchedSecond = [.. second.Select(value => 1e-100 * Math.Exp(20 * value))];

        Assert.Equal(
            HypothesisTest.MannWhitney(first, second), HypothesisTest.MannWhitney(stretchedFirst, stretchedSecond));
        Assert.Equal(
            HypothesisTest.KruskalWallis([first, second], new Random(1), shuffles: 99),
            HypothesisTest.KruskalWallis([stretchedFirst, stretchedSecond], new Random(1), shuffles: 99));
    }

    [Fact]
    public void RankTests_WhenTheGroupsAreSwapped_HaveTheSamePValue()
    {
        double[] first = [1, 3, 8, 8];
        double[] second = [2, 9, 11, 14];

        var mannWhitney = HypothesisTest.MannWhitney(first, second);
        var wilcoxon = HypothesisTest.WilcoxonSignedRank(first, second);
        var sign = HypothesisTest.Sign(first, second);

        // of the 16 pairs, the ranks 1 to 4 and the 4 signs, the other group gets what the first does not
        Assert.Equal(
            mannWhitney with { Statistic = 16 - mannWhitney.Statistic }, HypothesisTest.MannWhitney(second, first));
        Assert.Equal(
            wilcoxon with { Statistic = 10 - wilcoxon.Statistic }, HypothesisTest.WilcoxonSignedRank(second, first));
        Assert.Equal(sign with { Statistic = 4 - sign.Statistic }, HypothesisTest.Sign(second, first));
    }

    [Fact]
    public void RankTests_WhenNothingDiffers_Throw()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Throws<CalculationException>(() => HypothesisTest.WilcoxonSignedRank([0.1 + 0.2, 1], [0.3, 1]));
        Assert.Throws<CalculationException>(() => HypothesisTest.Sign([0.1 + 0.2, 1], [0.3, 1]));
        Assert.Throws<CalculationException>(() => HypothesisTest.KruskalWallis([[2, 2], [2]], new Random(1)));
    }

    [Fact]
    public void RankTests_WhenTheValuesAreWrong_ThrowNamingThem()
    {
        var random = new Random(1);

        Assert.Throws<ArgumentException>("first", () => HypothesisTest.MannWhitney([], [1]));
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.MannWhitney([1], [double.NaN]));
        Assert.Throws<ArgumentException>("second", () => HypothesisTest.WilcoxonSignedRank([1, 2], [1]));
        Assert.Throws<ArgumentException>("first", () => HypothesisTest.Sign([], []));
        Assert.Throws<ArgumentException>("groups", () => HypothesisTest.KruskalWallis([[1, 2]], random));
        Assert.Throws<ArgumentException>("groups[1]", () => HypothesisTest.KruskalWallis([[1, 2], []], random));
        Assert.Throws<ArgumentOutOfRangeException>(
            "shuffles", () => HypothesisTest.KruskalWallis([[1], [2]], random, shuffles: 0));
    }
}
