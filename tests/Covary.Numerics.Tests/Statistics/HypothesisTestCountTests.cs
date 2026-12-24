using Covary.Numerics.Arithmetic;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestCountTests
{
    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the squared distances over the expected counts are 5^2 / 50 + 5^2 / 25 + 0 = 1.5
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([45, 30, 25], [50, 25, 25]);

        // with 2 degrees of freedom, the area above x is exp(-x / 2)
        Assert.Equal(1.5, result.Statistic, precision: 12);
        Assert.Equal(Math.Exp(-0.75), result.PValue, precision: 12);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([16, 18, 16, 14, 12, 12], [16, 16, 16, 16, 16, 8]);

        // from the documentation of scipy.stats.chisquare
        Assert.Equal(3.5, result.Statistic, precision: 12);
        Assert.Equal(0.62338762774958223, result.PValue, precision: 12);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenASettingWasEstimated_AgreesWithSciPy()
    {
        // from the documentation of scipy.stats.chisquare, with ddof=1
        var expected = Enumerable.Repeat(88 / 6.0, 6).ToArray();
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([16, 18, 16, 14, 12, 12], expected, estimatedParameters: 1);

        Assert.Equal(0.7357588823428847, result.PValue, precision: 12);
        Assert.Equal(4, result.NullDistribution.DegreesOfFreedom);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenTheRateWasEstimated_HasAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // 200 draws from a Poisson, counted as 0, 1, ..., 6 and more, against a Poisson with the mean of those draws
        const int Samples = 2_000;
        var random = new Random(1);

        var pValues = new double[Samples];
        for (var sample = 0; sample < Samples; sample++)
        {
            var draws = new Poisson(3).Sample(random, 200);
            var observed = new int[7];
            foreach (var draw in draws) observed[Math.Min(draw, 6)]++;

            var fitted = new Poisson(draws.Average());
            double[] expected = [
                .. Enumerable.Range(0, 6).Select(value => 200 * fitted.Probability(value)),
                200 * fitted.ProbabilityAbove(5)];

            pValues[sample] =
                HypothesisTest.ChiSquaredGoodnessOfFit(observed, expected, estimatedParameters: 1).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void McNemar_WhenGivenRsExample_AgreesWithSciPy()
    {
        // the approval of a president in two surveys of the same 1,600 people, from the documentation of R's
        // mcnemar.test. The p-value is that of scipy.stats.binomtest(150, 236)
        var result = HypothesisTest.McNemar(yesThenNo: 150, noThenYes: 86);

        var expected = 3.715936139571388e-05;
        Assert.Equal(150, result.Statistic);
        Assert.Equal(expected, result.PValue, expected * 1e-10);
        Assert.Equal(236, result.NullDistribution.Trials);
    }

    [Fact]
    public void McNemar_WhenAnswersAreOnesAndZeros_IsTheSignTest()
    {
        double[] before = [1, 1, 1, 1, 1, 0, 0, 1, 0];
        double[] after = [0, 0, 0, 0, 0, 1, 0, 1, 0];

        // 5 or more heads in 6 flips have a probability of (6 + 1) / 64, and so have 1 or fewer
        var result = HypothesisTest.McNemar(yesThenNo: 5, noThenYes: 1);

        Assert.Equal(14 / 64.0, result.PValue, precision: 14);
        Assert.Equal(HypothesisTest.Sign(before, after), result);
        Assert.Equal(1, HypothesisTest.McNemar(3, 3).PValue);
    }

    [Fact]
    public void McNemar_WhenOneSided_CountsTheResultItself()
    {
        // 8, 9 or 10 heads in 10 flips have a probability of (45 + 10 + 1) / 1024
        var result = HypothesisTest.McNemar(yesThenNo: 8, noThenYes: 2);

        Assert.Equal(56 / 1024.0, result.NullDistribution.ProbabilityAbove((int)result.Statistic - 1), precision: 14);
    }

    [Fact]
    public void McNemar_WhenTheCountsAreWrong_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("yesThenNo", () => HypothesisTest.McNemar(-1, 2));
        Assert.Throws<ArgumentOutOfRangeException>("noThenYes", () => HypothesisTest.McNemar(2, -1));
        Assert.Throws<CalculationException>(() => HypothesisTest.McNemar(0, 0));
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenThePValueIsTiny_KeepsItsDigits()
    {
        // 100^2 / 100 twice is 200, with 1 degree of freedom
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([200, 0], [100, 100]);

        // worked out to 40 digits in Python's mpmath. 1 minus the area below 200 would give 0
        var expected = 2.08848758376254476e-45;
        Assert.Equal(expected, result.PValue, expected * 1e-11);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenProbabilitiesAreRounded_AcceptsTheTotal()
    {
        // the three add up to 99.99999999999999
        var third = 1 / 3.0 * 100;
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([34, 33, 33], [third, third, third]);

        // (4/9 + 1/9 + 1/9) / (100/3) = 0.02
        Assert.Equal(0.02, result.Statistic, precision: 12);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenTheTotalIsBeyondAnInt_StillAddsUp()
    {
        var result = HypothesisTest.ChiSquaredGoodnessOfFit([2_000_000_000, 2_000_000_000], [2e9, 2e9]);

        Assert.Equal(1, result.PValue);
    }

    [Fact]
    public void ChiSquaredIndependence_WhenGivenSciPysExample_AgreesWithSciPy()
    {
        // the columns add up to 30, 30 and 40, and the rows to 40 and 60, so expect 12, 12, 16 and 18, 18, 24
        // 4 / 12 + 4 / 12 + 16 / 16 + 4 / 18 + 4 / 18 + 16 / 24 = 25 / 9
        var result = HypothesisTest.ChiSquaredIndependence(Matrix<int>.From([[10, 10, 20], [20, 20, 20]]));

        // the documentation of scipy.stats.chi2_contingency has 0.24935220877729619, which is exp(-25 / 18)
        Assert.Equal(25 / 9.0, result.Statistic, precision: 12);
        Assert.Equal(0.24935220877729619, result.PValue, precision: 12);
    }

    [Fact]
    public void ChiSquaredIndependence_WhenGivenPartyByGender_AgreesWithR()
    {
        // the example of R's chisq.test, from Agresti (2007), which prints X-squared = 30.07, df = 2 and
        // p-value = 2.954e-07
        var result = HypothesisTest.ChiSquaredIndependence(Matrix<int>.From([[762, 327, 468], [484, 239, 477]]));

        Assert.Equal(30.07, result.Statistic, precision: 2);
        Assert.Equal(2.954e-7, result.PValue, precision: 10);
    }

    [Fact]
    public void ChiSquaredIndependence_WhenRowsAndColumnsSwap_GivesTheSameAnswer()
    {
        var table = Matrix<int>.From([[12, 5, 9, 30], [7, 7, 14, 21], [20, 11, 6, 18]]);

        var result = HypothesisTest.ChiSquaredIndependence(table);
        var swapped = HypothesisTest.ChiSquaredIndependence(table.Transpose());

        Assert.Equal(result.Statistic, swapped.Statistic, precision: 12);
        Assert.Equal(result.PValue, swapped.PValue, precision: 12);

        // 3 rows and 4 columns have 2 * 3 free counts
        Assert.Equal(6, result.NullDistribution.DegreesOfFreedom);
    }

    [Fact]
    public void ChiSquaredTests_WhenTheNullHypothesisIsTrue_HaveAPValueBelowEachLevelAsOftenAsTheLevelSays()
    {
        // put 200 people in a table of 2 by 3, with a row and a column that do not depend on each other
        const int Samples = 2_000;
        double[] expected = [60, 36, 24, 40, 24, 16];
        var random = new Random(1);

        var fit = new double[Samples];
        var independence = new double[Samples];
        for (var i = 0; i < Samples; i++)
        {
            var table = new Matrix<int>(2, 3);
            for (var person = 0; person < 200; person++)
            {
                var row = random.NextDouble() < 0.6 ? 0 : 1;
                var column = random.NextDouble() switch { < 0.5 => 0, < 0.8 => 1, _ => 2 };
                table[row, column]++;
            }

            fit[i] = HypothesisTest.ChiSquaredGoodnessOfFit([.. table.Row(0), .. table.Row(1)], expected).PValue;
            independence[i] = HypothesisTest.ChiSquaredIndependence(table).PValue;
        }

        AssertShareBelowEachLevel(fit);
        AssertShareBelowEachLevel(independence);
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenExpectedDoesNotAddUpToObserved_Throws()
    {
        // probabilities in place of counts
        var exception = Assert.Throws<ArgumentException>(
            "expected", () => HypothesisTest.ChiSquaredGoodnessOfFit([45, 30, 25], [0.5, 0.25, 0.25]));

        Assert.Contains("expected adds up to 1, but observed to 100", exception.Message);
        Assert.Throws<ArgumentException>("expected", () => HypothesisTest.ChiSquaredGoodnessOfFit([0, 0], [1, 1]));

        // rounded by hand, so one count in 10,000 is missing
        Assert.Throws<ArgumentException>(
            "expected", () => HypothesisTest.ChiSquaredGoodnessOfFit([34, 33, 33], [33.33, 33.33, 33.33]));
    }

    [Fact]
    public void ChiSquaredGoodnessOfFit_WhenCountsAreWrong_Throws()
    {
        Assert.Throws<ArgumentException>("expected", () => HypothesisTest.ChiSquaredGoodnessOfFit([1, 2], [1, 1, 1]));
        Assert.Throws<ArgumentException>("observed", () => HypothesisTest.ChiSquaredGoodnessOfFit([5], [5]));
        Assert.Throws<ArgumentException>("observed", () => HypothesisTest.ChiSquaredGoodnessOfFit([1, 1], [1, 1], 1));
        Assert.Throws<ArgumentOutOfRangeException>(
            "estimatedParameters", () => HypothesisTest.ChiSquaredGoodnessOfFit([1, 1], [1, 1], -1));
        Assert.Throws<ArgumentException>("observed", () => HypothesisTest.ChiSquaredGoodnessOfFit([-1, 3], [1, 1]));
    }

    [Theory]
    [InlineData(0)] // a count that cannot happen, so any at all is infinitely far away
    [InlineData(-1)]
    [InlineData(double.NaN)]
    public void ChiSquaredGoodnessOfFit_WhenExpectedCountIsNotPositive_ThrowsNamingItsPosition(double bad)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "expected[1]", () => HypothesisTest.ChiSquaredGoodnessOfFit([2, 0], [2, bad]));
    }

    [Fact]
    public void ChiSquaredIndependence_WhenTableIsWrong_Throws()
    {
        AssertThrows([[1, 2, 3]], "1 by 3");
        AssertThrows([[1], [2]], "2 by 1");
        AssertThrows([[1, 2], [3, -4]], "table[1, 1]");
        AssertThrows([[1, 2], [0, 0]], "only zeros");
        AssertThrows([[1, 0], [2, 0]], "only zeros");

        static void AssertThrows(int[][] rows, string message)
        {
            var table = Matrix<int>.From(rows);
            var exception = Assert.Throws<ArgumentException>(
                "table", () => HypothesisTest.ChiSquaredIndependence(table));

            Assert.Contains(message, exception.Message);
        }
    }

    [Fact]
    public void FisherExact_WhenALadyTastesTea_CountsTheWaysToGuess()
    {
        // 4 of 8 cups had the milk in first, and she named 3 of them. A guess gets 0, 1, 2, 3, 4 right in
        // 1, 16, 36, 16, 1 of the 70 ways to choose 4 cups
        var result = HypothesisTest.FisherExact(Matrix<int>.From([[3, 1], [1, 3]]));

        // the documentation of R's fisher.test, with this example of Fisher's, has a one-sided p-value of 0.2429
        Assert.Equal(3, result.Statistic);
        Assert.Equal(34 / 70.0, result.PValue, precision: 14);
        Assert.Equal(17 / 70.0, result.NullDistribution.ProbabilityAbove(3 - 1), precision: 14);
        Assert.Equal(69 / 70.0, result.NullDistribution.CumulativeProbability(3), precision: 14);
    }

    [Fact]
    public void FisherExact_WhenTheTotalIsUpTo12_MatchesExactFractions()
    {
        for (var a = 0; a <= 12; a++)
        {
            for (var b = 0; a + b <= 12; b++)
            {
                for (var c = 0; a + b + c <= 12; c++)
                {
                    for (var d = a + b + c == 0 ? 1 : 0; a + b + c + d <= 12; d++)
                    {
                        var result = HypothesisTest.FisherExact(Matrix<int>.From([[a, b], [c, d]]));

                        Assert.Equal(ExactPValue(a, b, c, d), result.PValue, precision: 13);
                    }
                }
            }
        }

    }

    /// <summary>The number of ways is a whole number, so ties are exact.</summary>
    private static double ExactPValue(int a, int b, int c, int d)
    {
        var ways = Enumerable.Range(0, a + Math.Min(b, c) + 1)
            .Select(k => WholeNumbers.Combinations(a + b, k) * WholeNumbers.Combinations(c + d, a + c - k))
            .ToArray();
        var asExtreme = ways.Where(count => count <= ways[a]).Aggregate((x, y) => x + y);

        return new Fraction(asExtreme, WholeNumbers.Combinations(a + b + c + d, a + c)).ToDouble();
    }

    [Fact]
    public void FisherExact_WhenCountsAreRandom_MatchesExactFractions()
    {
        // the last table has rows with the same total, so each table has a mirror image that is exactly as likely
        var random = new Random(1);
        for (var i = 0; i < 40; i++)
        {
            var (a, b, c) = (random.Next(60), random.Next(60), random.Next(60));
            foreach (var d in new[] { random.Next(60), Math.Max(0, a + b - c) })
            {
                var expected = ExactPValue(a, b, c, d);

                Assert.Equal(
                    expected, HypothesisTest.FisherExact(Matrix<int>.From([[a, b], [c, d]])).PValue, 1e-11 * expected);
            }
        }
    }

    [Theory]
    [InlineData(0, 4, 4, 7, 2, 2, 2, 9, 0.5164835164835165)]
    [InlineData(0, 6, 7, 4, 5, 1, 2, 9, 0.034502262443438916)]
    [InlineData(10, 20, 45, 74, 12, 18, 43, 76, 0.8326346166824365)]
    public void FisherExact_WhenTwoTablesAreExactlyAsLikely_CountsBothForEither(
        int a, int b, int c, int d, int a2, int b2, int c2, int d2, double pValue)
    {
        // the totals are the same, but the tables are no mirror images. For the first two, there are
        // C(4, 0) * C(11, 4) = 330 = C(4, 2) * C(11, 2) ways. The p-values are from fractions in Python
        Assert.Equal(pValue, HypothesisTest.FisherExact(Matrix<int>.From([[a, b], [c, d]])).PValue, 1e-12);
        Assert.Equal(pValue, HypothesisTest.FisherExact(Matrix<int>.From([[a2, b2], [c2, d2]])).PValue, 1e-12);
    }

    [Fact]
    public void FisherExact_WhenTwoTablesAreAlmostAsLikely_CountsTheOtherOnlyIfItIsLessLikely()
    {
        // the second is 2.6e-8 more likely than the first, and the next one towards the middle far more
        // the p-values are from fractions in Python
        var lessLikely = HypothesisTest.FisherExact(Matrix<int>.From([[279, 862], [441, 1_285]]));
        var moreLikely = HypothesisTest.FisherExact(Matrix<int>.From([[294, 847], [426, 1_300]]));

        Assert.Equal(0.5097621355280008, lessLikely.PValue, 1e-11);
        Assert.Equal(0.5379910953494917, moreLikely.PValue, 1e-11);
        Assert.Equal(moreLikely.PValue - lessLikely.PValue, lessLikely.NullDistribution.Probability(294), 1e-11);
    }

    [Fact]
    public void FisherExact_WhenCountsAreAtTheEnds_StillAnswers()
    {
        // only the mirror image is as unlikely, and each is 1 of the C(1000, 500) ways
        var apart = HypothesisTest.FisherExact(Matrix<int>.From([[500, 0], [0, 500]])).PValue;
        var expected = new Fraction(2, WholeNumbers.Combinations(1_000, 500)).ToDouble();

        Assert.Equal(1, apart / expected, 1e-10);
        Assert.Equal(1, HypothesisTest.FisherExact(Matrix<int>.From([[int.MaxValue, 0], [0, 0]])).PValue);
    }

    [Fact]
    public void FisherExact_WhenCountsAreInTheTenThousands_CountsTheMirrorImage()
    {
        // both rows have the same total, so the p-value is twice the smaller tail
        var result = HypothesisTest.FisherExact(Matrix<int>.From([[20_000, 19_700], [19_700, 20_000]]));
        var tail = result.NullDistribution.ProbabilityAbove(20_000 - 1);

        Assert.Equal(2 * tail, result.PValue, 1e-10 * tail);
    }

    [Fact]
    public void FisherExact_WhenRowsOrColumnsSwap_GivesTheSamePValue()
    {
        // the first is the example of scipy.stats.fisher_exact, and the second is as lopsided as counts often are
        AssertSameHoweverTurned([[6, 2], [1, 4]], 0.10256410256410256);
        AssertSameHoweverTurned([[12, 988], [31, 8_969]], 0.0007633055439010135);

        static void AssertSameHoweverTurned(int[][] rows, double expected)
        {
            int[][] upsideDown = [rows[1], rows[0]];
            int[][] mirrored = [[rows[0][1], rows[0][0]], [rows[1][1], rows[1][0]]];
            foreach (var turned in new[] { rows, upsideDown, mirrored })
            {
                var table = Matrix<int>.From(turned);

                Assert.Equal(expected, HypothesisTest.FisherExact(table).PValue, expected * 1e-11);
                Assert.Equal(expected, HypothesisTest.FisherExact(table.Transpose()).PValue, expected * 1e-11);
            }
        }
    }

    [Fact]
    public void FisherExact_WhenARowHasOnlyZeros_FindsNothingSurprising()
    {
        // no other table has these totals, so this one had to happen
        var result = HypothesisTest.FisherExact(Matrix<int>.From([[0, 0], [5, 7]]));

        Assert.Equal(1, result.PValue, precision: 14);
    }

    [Fact]
    public void FisherExact_WhenTheTableIsWrong_Throws()
    {
        AssertThrows([[1, 2, 3], [4, 5, 6]], "2 by 3");
        AssertThrows([[1, -2], [3, 4]], "table[0, 1] is -2");
        AssertThrows([[0, 0], [0, 0]], "add up to 0");
        AssertThrows([[int.MaxValue, 0], [1, 0]], "add up to 2147483648");

        static void AssertThrows(int[][] rows, string expected)
        {
            var table = Matrix<int>.From(rows);
            var error = Assert.Throws<ArgumentException>("table", () => HypothesisTest.FisherExact(table));
            Assert.Contains(expected, error.Message);
        }
    }
}
