using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

/// <summary>
/// What counts as a tie, as a total that adds up, or as a probability that fell, right below and right above each
/// limit, and p-values far out in the tails. The answers are counted by hand or have a formula.
/// </summary>
public class HypothesisTestLimitTests
{
    // powers of 2, near 1e-6, 1 and 1e6, so that a whole number of gaps between doubles is exact
    private static readonly double[] Sizes = [Math.Pow(2, -20), 1, Math.Pow(2, 20)];

    private static double Gap(double size) => Math.BitIncrement(size) - size;

    [Fact]
    public void PairedRankTests_WhenValuesAreFewGapsApart_CountThemAsEqual()
    {
        // 4 gaps are 0.9e-15 of the size, and 5 are 1.1e-15
        foreach (var size in Sizes)
        {
            double[] same = [size, size, size];
            double[] MovedBy(int gaps) => [size + gaps * Gap(size), size, 3 * size];

            // only the last pair differs, so there is 1 of 1, and either sign is as likely
            Assert.Equal(1, HypothesisTest.Sign(MovedBy(4), same).Statistic);
            Assert.Equal(1, HypothesisTest.WilcoxonSignedRank(MovedBy(4), same).Statistic);

            // now the first pair counts too: 2 of 2, with the ranks 1 and 2
            Assert.Equal(2, HypothesisTest.Sign(MovedBy(5), same).Statistic);
            Assert.Equal(3, HypothesisTest.WilcoxonSignedRank(MovedBy(5), same).Statistic);

            Assert.Throws<CalculationException>(() => HypothesisTest.Sign([size + 4 * Gap(size)], [size]));
        }
    }

    [Fact]
    public void WilcoxonSignedRank_WhenDifferencesAreFewGapsApart_CountsThemAsTies()
    {
        // the differences are -size and size, and a little more. Tied, both have rank 1.5, and otherwise 1 and 2
        // the limit is added to the size, which rounds it from 4.5 gaps to 5
        foreach (var size in Sizes)
        {
            Assert.Equal(1.5, HypothesisTest.WilcoxonSignedRank([0, size + 5 * Gap(size)], [size, 0]).Statistic);
            Assert.Equal(2, HypothesisTest.WilcoxonSignedRank([0, size + 6 * Gap(size)], [size, 0]).Statistic);
        }
    }

    [Fact]
    public void Permutation_WhenTwoSplitsAreAlmostAsFarApart_CountsBothOnlyWithinRounding()
    {
        // of -1, 0 and 1 + 2 * more, the last one alone is 1.5 + 2 * more above the mean of the others, and the first
        // 1.5 + more below. If that is a tie, 2 of the 3 splits are as far apart, and otherwise only 1 is
        foreach (var unit in new[] { 1e-6, 1, 1e6 })
        {
            // these are decimals if 2 * more is at most 1e-12, and sevenths are never decimals
            foreach (var (more, share) in new[] { (0.4e-12, 2 / 3.0), (0.6e-12, 1 / 3.0), (0.01, 1 / 3.0) })
            {
                AssertShare(share, unit * (1 + 2 * more), -unit);
            }

            foreach (var (more, share) in new[] { (0.5e-14, 2 / 3.0), (2e-14, 1 / 3.0) })
            {
                AssertShare(share, unit / 7 * (1 + 2 * more), -unit / 7);
            }
        }

        // 1e-13 of the value away from decimals of 9 digits, and of 10
        AssertShare(2 / 3.0, 99_999_999.9 * (1 + 1e-13), -99_999_999.9);
        AssertShare(1 / 3.0, 999_999_999.9 * (1 + 1e-13), -999_999_999.9);

        static void AssertShare(double share, double high, double low)
        {
            var result = HypothesisTest.Permutation([high], [low, 0], new Random(1), shuffles: 999);

            // 5 standard errors of 999 shuffles are 0.075
            Assert.InRange(result.PValue, share - 0.075, share + 0.075);

            // the statistic is that of the values as they were given
            Assert.Equal(high - low / 2, result.Statistic, 1e-15 * high);
        }
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenTheTotalsDiffer_AllowsOneIn100Million()
    {
        foreach (var half in new[] { 5, 5_000, 500_000_000 })
        {
            double[] Expected(double share) => [half, half + 2.0 * half * share];

            Assert.Equal(1, HypothesisTest.ChiSquaredGoodnessOfFit([half, half], Expected(0.9e-8)).PValue, 1e-3);
            Assert.Equal(1, HypothesisTest.ChiSquaredGoodnessOfFit([half, half], Expected(-0.9e-8)).PValue, 1e-3);

            foreach (var share in new[] { 1.1e-8, -1.1e-8, 0.01 })
            {
                var error = Assert.Throws<ArgumentException>(
                    () => HypothesisTest.ChiSquaredGoodnessOfFit([half, half], Expected(share)));
                Assert.Contains("adds up to", error.Message);
            }
        }
    }

    [Fact]
    public void FisherExact_WhenAnotherTableIsAlmostAsLikely_LeavesItOut()
    {
        // in each, another table with the same totals is more likely by only 1.6e-7, 3.6e-7, 1e-6 or 8.4e-8 of itself
        // the p-values are from fractions in Python, and with that table they would be 0.0055, 0.151, 8.2e-14 and 0.39
        (Matrix<int> Table, double PValue)[] tables =
        [
            (new(2, 2) { [0, 0] = 16, [0, 1] = 6, [1, 0] = 88, [1, 1] = 134 }, 0.0032893156524551287),
            (new(2, 2) { [0, 0] = 14, [0, 1] = 47, [1, 0] = 63, [1, 1] = 123 }, 0.11507660192758208),
            (new(2, 2) { [0, 0] = 2, [0, 1] = 65, [1, 0] = 67, [1, 1] = 59 }, 4.3257141744670836e-14),
            (new(2, 2) { [0, 0] = 20, [0, 1] = 38, [1, 0] = 40, [1, 1] = 106 }, 0.31361807548372905)
        ];

        foreach (var (table, pValue) in tables)
            Assert.Equal(pValue, HypothesisTest.FisherExact(table).PValue, 1e-10 * pValue);
    }

    [Theory]
    [InlineData(0.9e-9, true)]
    [InlineData(1.1e-9, false)]
    public void KolmogorovSmirnov_WhenAProbabilityIsWrongByALittle_AllowsABillionth(double wrong, bool isAllowed)
    {
        // too large, too small, and falling from one value to the next
        Func<double, double>[] curves = [_ => 1 + wrong, _ => -wrong, x => 0.5 - wrong * x];

        foreach (var curve in curves)
        {
            var error = Record.Exception(() => HypothesisTest.KolmogorovSmirnov([0, 1], curve));

            Assert.True(isAllowed ? error is null : error is ArgumentException, $"{error}");
        }
    }

    [Fact]
    public void KolmogorovSmirnov_WhenTheDistanceIsTiny_ReachesOneWithoutAJump()
    {
        // with 10,000 values, x = 100.12 * distance passes 0.2 between these two, where 1 - p is only 5e-13
        foreach (var distance in new[] { 0.00199, 0.00201 })
        {
            double[] values = [.. Enumerable.Range(0, 10_000).Select(i => (i + 0.5) / 10_000)];
            var result = HypothesisTest.KolmogorovSmirnov(values, x => Math.Max(0, x - distance + 0.00005));

            Assert.Equal(distance, result.Statistic, 1e-12);
            Assert.Equal(1, result.PValue, 1e-12);
        }
    }

    // ----- far out in the tails ------

    [Fact]
    public void TTests_WhenTIsHuge_KeepTheDigitsOfThePValue()
    {
        // two values have 1 degree of freedom, where the area beyond -t and t is 2 / pi * atan(1 / t)
        // 0 and 2 have a mean of 1 and a standard error of 1, so t = 1 - mean
        // two groups of 2 have 2 degrees of freedom, and the area is 1 - t / root(2 + t^2). Written without the
        // subtraction, that is 2 / (root(2 + t^2) * (root(2 + t^2) + t))
        for (var t = 1e-3; t < 1e15; t *= 10)
        {
            foreach (var unit in new[] { 1e-6, 1, 1e6 })
            {
                var one = 2 / Math.PI * Math.Atan(1 / t);
                AssertClose(one, HypothesisTest.OneSampleT([0, 2 * unit], (1 + t) * unit).PValue, 1e-11 + 1e-15 / t, t);

                // both groups have a variance of 2, so the standard error of the difference is root(2)
                var root = Math.Sqrt(2 + t * t);
                var two = 2 / (root * (root + t));
                double[] near = [0, 2 * unit];
                double[] far = [Math.Sqrt(2) * t * unit, (2 + Math.Sqrt(2) * t) * unit];
                if (t > 1e8) continue; // beyond that, 2 disappears in the rounding of the far group

                const double tolerance = 1e-7;
                AssertClose(two, HypothesisTest.PooledT(near, far).PValue, tolerance, t);
                AssertClose(two, HypothesisTest.WelchT(near, far).PValue, tolerance, t);
                AssertClose(two, HypothesisTest.OneWayAnova([near, far]).PValue, tolerance, t);

                // for two groups, the studentized range is root(2) * t. It takes far longer, so only for 1 and 1e6
                if (unit != 1 || Math.Round(Math.Log10(t)) % 6 != 0) continue;
                AssertClose(two, HypothesisTest.Tukey([near, far], 0.95)[0].PValue, tolerance, t);
                AssertClose(two, HypothesisTest.GamesHowell([near, far], 0.95)[0].PValue, tolerance, t);
            }
        }
    }

    [Fact]
    public void Comparisons_WhenTheConfidenceIsAnything_ReachAsFarAsStudentsT()
    {
        // two groups of 2 again. The middle c of a StudentT with 2 degrees of freedom ends at
        // t = c * root(2) / root(1 - c^2), and the standard error is root(2)
        foreach (var confidence in new[] { 0.001, 1 - 1e-9 })
        {
            var t = confidence * Math.Sqrt(2) / Math.Sqrt((1 - confidence) * (1 + confidence));

            foreach (var pair in new[]
            {
                HypothesisTest.Tukey([[0, 2], [5, 7]], confidence)[0],
                HypothesisTest.GamesHowell([[0, 2], [5, 7]], confidence)[0]
            })
                AssertClose(t * Math.Sqrt(2), pair.Interval.Upper - pair.Difference, 1e-9, confidence);
        }
    }

    [Fact]
    public void RankTests_WhenEveryValuePointsOneWay_CountOneArrangementInAll()
    {
        // only this order and its reverse are as extreme: 2 of (2 * n choose n), of 2^n or of n! of them
        // two groups of 100 are the largest that MannWhitney counts without being asked
        foreach (var n in new[] { 1, 2, 3, 10, 100 })
        {
            var choices = Enumerable.Range(1, n).Aggregate(1.0, (product, k) => product * (n + k) / k);
            var orders = Enumerable.Range(1, n).Aggregate(1.0, (product, k) => product * k);
            double[] low = [.. Enumerable.Range(0, n).Select(i => (double)i)];
            double[] high = [.. low.Select(value => value + n)];

            AssertClose(Math.Min(1, 2 / choices), HypothesisTest.MannWhitney(low, high).PValue, 1e-11, n);
            AssertClose(Math.Min(1, 2 / choices), HypothesisTest.KolmogorovSmirnov(low, high).PValue, 1e-11, n);
            AssertClose(Math.Pow(2, 1 - n), HypothesisTest.WilcoxonSignedRank(high, low).PValue, 1e-11, n);
            AssertClose(Math.Pow(2, 1 - n), HypothesisTest.Sign(high, low).PValue, 1e-11, n);
            if (n > 1) AssertClose(2 / orders, HypothesisTest.Kendall(low, high, new Random(1)).PValue, 1e-11, n);
        }
    }

    private static void AssertClose(double expected, double actual, double tolerance, double at) => Assert.True(
        Math.Abs(actual - expected) <= tolerance * expected, $"At {at:R} it gave {actual:R}, and not {expected:R}");
}
