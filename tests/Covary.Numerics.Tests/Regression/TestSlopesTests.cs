using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Regression;

/// <summary>Whether several inputs matter together, asked of a line, of a yes or no, and of counts.</summary>
public class TestSlopesTests
{
    // ----- a line ------

    [Fact]
    public void TestSlopes_WhenTheInputsAreGroups_IsTheAnalysisOfVariance()
    {
        // three groups of two, with means 2, 3 and 7 around a mean of 4
        // between them: 2 * (2^2 + 1^2 + 3^2) = 28, over 2 columns. Within them: 6 values are 1 away, over 6 - 3
        double[][] groups = [[1, 3], [2, 4], [6, 8]];
        var fit = LinearRegression.Fit(ThreeGroups(perGroup: 2), [.. groups.SelectMany(group => group)]);

        var test = fit.TestSlopes(0..2);

        // for 2 columns the tail of F is (1 + 2 * F / 3)^(-3/2), with 3 degrees of freedom
        Assert.Equal(14.0 / 2, test.Statistic, 1e-13);
        Assert.Equal(Math.Pow(17.0 / 3, -1.5), test.PValue, 1e-14);
        Assert.Equal(new FisherF(2, 3), test.NullDistribution);
        Assert.Equal(HypothesisTest.OneWayAnova(groups).PValue, test.PValue, 1e-14);
    }

    [Fact]
    public void TestSlope_WhenGivenOneInput_IsTheSlopeInStandardErrors()
    {
        // the slope of (0, 1), (1, 2), (2, 6) is 2.5, with a variance of 1.5 / 2
        // with 1 degree of freedom, StudentT is a Cauchy, and its tail is 1/2 - atan(t) / pi
        var fit = LinearRegression.Fit([0, 1, 2], [1, 2, 6]);

        var test = fit.TestSlope(0);

        var t = 2.5 / Math.Sqrt(0.75);
        Assert.Equal(t, test.Statistic, 1e-14);
        Assert.Equal(1 - 2 * Math.Atan(t) / Math.PI, test.PValue, 1e-14);

        // F for one input is t^2, and says the same
        Assert.Equal(t * t, fit.TestSlopes(0..1).Statistic, 1e-13);
        Assert.Equal(test.PValue, fit.TestSlopes(0..1).PValue, 1e-14);
    }

    [Fact]
    public void TestSlopes_WhenPointsHaveErrors_ComparesWithAFitWithoutTheInputs()
    {
        // the definition: how much the sum of squares grows without them, for each input, over the variance
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            var points = random.Next(8, 40);
            var x = Matrix<double>.Create(points, 5, (_, j) => (random.NextDouble() + 3) * Math.Pow(10, 5 * j));
            var y = Enumerable.Range(0, points).Select(_ => random.NextDouble()).ToArray();
            var errors = Enumerable.Range(0, points).Select(_ => 0.1 + random.NextDouble()).ToArray();
            var withoutThem = Matrix<double>.Create(points, 3, (i, j) => x[i, j == 0 ? 0 : j + 2]);

            var fit = LinearRegression.Fit(x, y, errors);
            var growth = SumOfSquares(LinearRegression.Fit(withoutThem, y, errors)) - SumOfSquares(fit);
            var expected = growth / 2 / (SumOfSquares(fit) / fit.DegreesOfFreedom);

            Assert.Equal(expected, fit.TestSlopes(1..3).Statistic, 1e-9 * (1 + expected));
        }

        static double SumOfSquares(LinearRegression fit) =>
            Math.Pow(fit.ResidualStandardDeviation, 2) * fit.DegreesOfFreedom;
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void TestSlopes_WhenUnitsChange_GivesTheSame(double unit)
    {
        var x = Matrix<double>.Create(20, 3, (i, j) => Math.Sin(i * (j + 1.5)));
        var y = Enumerable.Range(0, 20).Select(i => Math.Cos(7 * i)).ToArray();

        var expected = LinearRegression.Fit(x, y).TestSlopes(1..3);
        var actual = LinearRegression.Fit(x * unit, [.. y.Select(value => value * unit)]).TestSlopes(1..3);

        Assert.Equal(expected.Statistic, actual.Statistic, 1e-13);
        Assert.Equal(expected.PValue, actual.PValue, 1e-13);
    }

    [Fact]
    public void TestSlopes_WhenNoMonthMatters_IsRarelySmallAndOneOfElevenOftenIs()
    {
        // 10 years of noise, with a column for each month but the first
        const int Samples = 1_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);
        var months = Matrix<double>.Create(120, 11, (i, j) => i % 12 == j + 1 ? 1 : 0);

        var (falseAlarms, oneOfEleven) = (0, 0);
        for (var sample = 0; sample < Samples; sample++)
        {
            var fit = LinearRegression.Fit(months, normal.Sample(random, 120));

            if (fit.TestSlopes(..).PValue <= 0.05) falseAlarms++;
            if (Enumerable.Range(0, 11).Any(month => fit.TestSlope(month).PValue <= 0.05)) oneOfEleven++;
        }

        AssertShare(0.05, falseAlarms, Samples);
        Assert.InRange(oneOfEleven, 0.25 * Samples, 0.35 * Samples);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-3)]
    public void TestSlopes_WhenTheLinePassesThroughEveryPoint_Throws(double smallestError)
    {
        // y = 100.1 + 0.3 * x0, and x1 does not matter. The residuals are only the rounding of y
        var x = Matrix<double>.Create(6, 2, (i, j) => j == 0 ? 0.7 * i : i * i % 5);
        var y = Enumerable.Range(0, 6).Select(i => 100.1 + 0.3 * x[i, 0]).ToArray();
        var fit = LinearRegression.Fit(x, y, [smallestError, 1, smallestError, smallestError, 1, smallestError]);

        Assert.Throws<CalculationException>(() => fit.TestSlope(1));
        Assert.Throws<CalculationException>(() => fit.TestSlopes(0..2));
    }

    [Fact]
    public void TestSlopes_WhenLargeTermsCancelOnAnExactLine_StillThrows()
    {
        // y = 0.3 * x0 - 0.3 * x1, which is 0 at the precise points. The residuals there are the rounding of the terms,
        // and so are larger than the rounding of y
        double[][] precise = [[712.31, 712.31], [-388.7, -388.7], [95.13, 95.13], [-941.9, -941.9]];
        double[][] others = [[10.7, 903.1], [-520.3, 44.9], [333.3, -610.7]];
        var x = Matrix<double>.From([.. precise, .. others]);
        var y = Enumerable.Range(0, 7).Select(i => 0.3 * x[i, 0] - 0.3 * x[i, 1]).ToArray();

        var fit = LinearRegression.Fit(x, y, [1e-6, 1e-6, 1e-6, 1e-6, 1, 1, 1]);

        Assert.Throws<CalculationException>(() => fit.TestSlopes(0..2));
    }

    [Fact]
    public void TestSlope_WhenATinyErrorHoldsTheLineAtOnePoint_StillFindsTheNoise()
    {
        // the line has to pass through (0, 0), and misses the others by about 20,000
        var fit = LinearRegression.Fit([0, 1, 2, 3], [0, 320_000, 590_000, 910_000], [1e-9, 20_000, 20_000, 20_000]);

        // through the origin, slope = sum(x * y) / sum(x^2), and its variance is s^2 / sum(x^2)
        var slope = (320_000 + 2 * 590_000 + 3 * 910_000) / 14.0;
        var misses = new[] { 320_000 - slope, 590_000 - 2 * slope, 910_000 - 3 * slope };
        var error = Math.Sqrt(misses.Sum(miss => miss * miss) / 2 / 14);

        Assert.Equal(slope / error, fit.TestSlope(0).Statistic, 1e-9);
    }

    // ----- a yes or no ------

    [Fact]
    public void TestSlopes_WhenOneTwoOrThreeOfFourSayYes_GivesTheRatioOfTheLikelihoods()
    {
        // the curve gives each group its share: 1/4, 2/4 and 3/4. Without the groups, everybody has 1/2
        // for 2 columns the tail of the chi-squared is exp(-statistic / 2), which is the ratio of the likelihoods
        var fit = LogisticRegression.Fit(
            ThreeGroups(perGroup: 4),
            [true, false, false, false, true, true, false, false, true, true, true, false]);

        var test = fit.TestSlopes(0..2);

        var with = Math.Pow(0.25, 2) * Math.Pow(0.75, 6) * Math.Pow(0.5, 4);
        Assert.Equal(Math.Pow(0.5, 12) / with, test.PValue, 1e-13);
        Assert.Equal(new ChiSquared(2), test.NullDistribution);
    }

    [Fact]
    public void TestSlopes_WhenAYesDependsOnADoseToo_AgreesWithManyDigits()
    {
        // doses of 1 to 8 in each of three groups. Expected values from Newton's method with 40 digits, in mpmath
        var x = Matrix<double>.Create(24, 3, (i, j) => j == 0 ? i % 8 + 1 : i / 8 == j ? 1 : 0);
        int[] yes = [2, 4, 5, 6, 7, 12, 15, 17, 19, 20, 22, 23];
        var fit = LogisticRegression.Fit(x, [.. Enumerable.Range(0, 24).Select(i => yes.Contains(i))]);

        Assert.Equal(4.39214141943, fit.TestSlopes(1..3).Statistic, 1e-10);
        Assert.Equal(0.11123939262, fit.TestSlopes(1..3).PValue, 1e-10);
        Assert.Equal(8.08259960628, fit.TestSlopes(0..1).Statistic, 1e-10);
        Assert.Equal(0.00446922885311, fit.TestSlopes(0..1).PValue, 1e-10);
    }

    [Fact]
    public void TestSlopes_WhenInputsOfAYesDoNotMatter_IsRarelySmall()
    {
        const int Samples = 1_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var falseAlarms = 0;
        for (var sample = 0; sample < Samples; sample++)
        {
            var x = Matrix<double>.Create(200, 4, (_, _) => normal.Sample(random));
            var y = Enumerable.Range(0, 200).Select(i => random.NextDouble() < 1 / (1 + Math.Exp(-x[i, 0]))).ToArray();

            if (LogisticRegression.Fit(x, y).TestSlopes(1..4).PValue <= 0.05) falseAlarms++;
        }

        AssertShare(0.05, falseAlarms, Samples);
    }

    // ----- counts ------

    [Fact]
    public void TestSlopes_WhenGivenTwoGroupsOfCounts_AgreesWithTheFormulas()
    {
        // the means are 4 and 16, and 10 without the groups. The totals are 8 and 32, so the log likelihood loses
        // 8 * log(4 / 10) + 32 * log(16 / 10). These counts have a dispersion of 2
        var fit = PoissonRegression.Fit([0, 0, 1, 1], [2, 6, 12, 20]);

        var plain = fit.TestSlopes(0..1);
        var test = fit.AsQuasiPoisson().TestSlopes(0..1);

        var lost = 2 * (8 * Math.Log(0.4) + 32 * Math.Log(1.6));
        Assert.Equal(lost, plain.Statistic, 1e-8);
        Assert.Equal(new ChiSquared(1), plain.NullDistribution);

        // the root of an F with 1 and 2 degrees of freedom is a StudentT, whose tails are 1 - t / root(2 + t^2)
        var f = lost / 2;
        Assert.Equal(f, test.Statistic, 1e-8);
        Assert.Equal(1 - Math.Sqrt(f / (2 + f)), test.PValue, 1e-9);
        Assert.Equal(new FisherF(1, 2), test.NullDistribution);
    }

    [Fact]
    public void TestSlopes_WhenGivenDobsonsTrial_AgreesWithRAndManyDigits()
    {
        // the counts of the example for glm in the manual of R, with 3 outcomes and 3 treatments
        // anova(glm, test = "Chisq") in R gives 5.4523 and 0.06547, and test = "F" for quasipoisson 2.1079 and 0.237
        // the values with more digits are from Newton's method with 40 digits, in mpmath
        var x = Matrix<double>.Create(9, 4, (i, j) => (j < 2 ? i % 3 == j + 1 : i / 3 == j - 1) ? 1 : 0);
        var fit = PoissonRegression.Fit(x, [18, 17, 15, 20, 10, 20, 25, 13, 12]);

        var plain = fit.TestSlopes(0..2);
        Assert.Equal(5.4523, plain.Statistic, 5e-5);
        Assert.Equal(0.06547, plain.PValue, 5e-6);
        Assert.Equal(new ChiSquared(2), plain.NullDistribution);

        var outcome = fit.AsQuasiPoisson().TestSlopes(0..2);

        Assert.Equal(1.29330040527, fit.Dispersion, 1e-9);
        Assert.Equal(2.10790345558, outcome.Statistic, 1e-9);
        Assert.Equal(0.237038851872, outcome.PValue, 1e-10);

        // every treatment has the same total, 50, so without them the fit is the same
        Assert.Equal(0, fit.TestSlopes(2..4).Statistic, 1e-12);
        Assert.Equal(1, fit.TestSlopes(2..4).PValue, 1e-12);
    }

    [Fact]
    public void TestSlopes_WhenCountsVaryLessThanAPoisson_DividesByTheDispersionOnlyIfAsked()
    {
        // means of 10 and 12, so the dispersion is (1^2 / 10 + 1^2 / 10) / 2 = 0.1
        var fit = PoissonRegression.Fit([0, 0, 1, 1], [9, 11, 12, 12]);

        var lost = 2 * (20 * Math.Log(10 / 11.0) + 24 * Math.Log(12 / 11.0));
        Assert.Equal(lost, fit.TestSlopes(..).Statistic, 1e-9);
        Assert.Equal(lost / 0.1, fit.AsQuasiPoisson().TestSlopes(..).Statistic, 1e-8);
    }

    [Fact]
    public void TestSlopes_WhenCountsAreLarge_KeepsTheDigits()
    {
        // half of the counts are m - d, and half are m + d. The log likelihoods are about 4e12, but twice their
        // difference is only 80: log(m + d) - log(m) is about d / m, so each count adds about d^2 / m = 0.4
        const int M = 1_000_000_000, D = 20_000;
        var x = Enumerable.Range(0, 200).Select(i => i % 2.0).ToArray();
        var fit = PoissonRegression.Fit(x, [.. x.Select(group => group == 0 ? M - D : M + D)]);

        // exp(line) rounds in its 15th digit, so 200 of them are up to 1e-3 off. Two sums of 4e12 would be 1e-2 off
        Assert.Equal(80, fit.TestSlopes(..).Statistic, 1e-3);
    }

    [Fact]
    public void TestSlopes_WhenCountsVaryFourTimesAsMuch_NeedsTheDispersion()
    {
        const int Samples = 1_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var (falseAlarms, asAPoisson) = (0, 0);
        for (var sample = 0; sample < Samples; sample++)
        {
            // a negative binomial with a mean of 20 * exp(0.3 * x0), and four times the variance of a Poisson
            var x = Matrix<double>.Create(60, 4, (_, _) => normal.Sample(random));
            var y = Enumerable.Range(0, 60).Select(i => NegativeBinomial
                .CountingFailures(20 * Math.Exp(0.3 * x[i, 0]) / 3, 0.25).Sample(random)).ToArray();

            var fit = PoissonRegression.Fit(x, y);
            if (fit.AsQuasiPoisson().TestSlopes(1..4).PValue <= 0.05) falseAlarms++;
            if (fit.TestSlopes(1..4).PValue <= 0.05) asAPoisson++;
        }

        AssertShare(0.05, falseAlarms, Samples);
        Assert.InRange(asAPoisson, 0.5 * Samples, Samples);
    }

    // ----- all three ------

    [Fact]
    public void TestSlopes_WhenBothGroupsAreTheSame_IsNotNegative()
    {
        // rounding alone would make both a little less than 0
        double[] nine = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        var yes = LogisticRegression.Fit(nine, [.. nine.Select((_, i) => i % 9 < 5)]);
        var mean = PoissonRegression.Fit([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [10, 0, 0, 0, 3, 10, 0, 0, 0, 3]);

        Assert.InRange(yes.TestSlopes(..).Statistic, 0, 1e-13);
        Assert.InRange(mean.TestSlopes(..).Statistic, 0, 1e-13);
    }

    [Fact]
    public void TestSlopes_WhenXAndYAreChangedAfterwards_StayThoseOfTheFit()
    {
        var x = ThreeGroups(perGroup: 3);
        double[] values = [1, 3, 2, 2, 4, 5, 6, 8, 9];
        bool[] answers = [true, false, false, true, false, true, true, true, false];
        int[] counts = [1, 3, 2, 2, 4, 5, 6, 8, 9];
        var line = LinearRegression.Fit(x, values);
        var yes = LogisticRegression.Fit(x, answers);
        var mean = PoissonRegression.Fit(x, counts);
        double[] PValues() =>
        [
            line.TestSlope(0).PValue, line.TestSlopes(..1).PValue,
            yes.TestSlopes(..1).PValue, mean.TestSlopes(..1).PValue
        ];
        var before = PValues();

        x[0, 1] = 100;
        (values[0], answers[0], counts[0]) = (100, false, 100);
        line.Slopes[0] = 100;

        Assert.Equal(before, PValues());
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(0, 3)]
    [InlineData(2, 3)]
    [InlineData(1, 0)]
    public void TestSlopes_WhenTheRangeHasNoInputsOrTooMany_Throws(int first, int end)
    {
        var x = ThreeGroups(perGroup: 2);
        var line = LinearRegression.Fit(x, [1, 3, 2, 4, 6, 8]);
        var yes = LogisticRegression.Fit(x, [true, false, true, false, false, true]);
        var mean = PoissonRegression.Fit(x, [1, 3, 2, 4, 6, 8]);

        var error = Assert.Throws<ArgumentOutOfRangeException>("inputs", () => line.TestSlopes(first..end));
        Assert.StartsWith("The number of inputs is 2, so give a range inside 0..2", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => yes.TestSlopes(first..end));
        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => mean.TestSlopes(first..end));
    }

    [Fact]
    public void TestSlopes_WhenARangeCountsFromTheEndOfMoreInputs_Throws()
    {
        var line = LinearRegression.Fit([0, 1, 2], [1, 2, 6]);

        Assert.Throws<ArgumentOutOfRangeException>("inputs", () => line.TestSlopes(^3..));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => line.TestSlope(1));
    }

    /// <summary>A column for the second group and one for the third, which are 1 there and 0 elsewhere.</summary>
    private static Matrix<double> ThreeGroups(int perGroup) =>
        Matrix<double>.Create(3 * perGroup, 2, (i, j) => i / perGroup == j + 1 ? 1 : 0);
}
