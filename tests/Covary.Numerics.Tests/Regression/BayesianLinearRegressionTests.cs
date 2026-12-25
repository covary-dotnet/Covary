using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class BayesianLinearRegressionTests
{
    private static readonly double[] Hours = [1, 2, 3, 4, 5];
    private static readonly double[] Marks = [52, 55, 61, 64, 68];
    private static readonly Normal StandardNormal = Normal.FromVariance(0, 1);

    [Fact]
    public void Answers_WhenThePriorSaysTwoMarksAnHour_AgreeWithAnIntegralOverTheSlope()
    {
        // expected values from mpmath, with 30 digits, by the other order of the two integrals: that over the noise on
        // paper, which leaves (sum of squares around a line with slope b)^(-4 / 2), and then a sum over b
        var fit = BayesianLinearRegression.Fit(Hours, Marks, slope: Normal.FromStandardDeviation(2, 1));
        var slope = fit.Slope(0);

        // least squares says 4.1, and the prior pulls it down
        Assert.Equal(3.8093070363565, slope.Mean, 1e-11);
        Assert.Equal(0.481164929423507, slope.StandardDeviation, 1e-11);
        Assert.Equal(2.51627452211734, slope.Quantile(0.025), 1e-11);
        Assert.Equal(4.46764586536987, slope.Quantile(0.975), 1e-11);
        Assert.Equal(0.937588142351756, slope.ProbabilityAbove(3), 1e-11);
        Assert.Equal(-8.37307784571051, fit.LogMarginalLikelihood, 1e-11);
        Assert.Equal(1.24486037194719, fit.NoiseStandardDeviation, 1e-11);
        Assert.Equal(5.11980973427798, fit.PredictObservation(6).Variance, 1e-10);

        Assert.Equal(71.4279211090695, fit.Predict(6).Mean, 1e-10);
        Assert.Equal(0.131077820742206, fit.Predict(6).CumulativeProbability(70), 1e-11);
        Assert.Equal(0.168035608382771, fit.PredictObservation(6).CumulativeProbability(70), 1e-11);
        AssertClose([.. Hours.Zip(Marks, (hour, mark) => mark - fit.Predict(hour).Mean)], fit.Residuals, 1e-12);

        AssertClose(
            [-1.629019628703, -2.3561386563108, -2.1681359639742, -1.3239797668419, -1.629019628703],
            fit.LeaveOneOutLogDensities(),
            1e-11);
    }

    [Fact]
    public void Answers_WhenThePriorsAreWide_AreThoseOfLeastSquares()
    {
        var random = new Random(1);
        var x = Matrix<double>.Create(12, 3, (_, _) => StandardNormal.Sample(random));
        double[] y =
            [.. Enumerable.Range(0, 12).Select(i => 5 + x[i, 0] - 2 * x[i, 1] + StandardNormal.Sample(random))];
        y[4] += 20;

        var line = LinearRegression.Fit(x, y);
        var fit = BayesianLinearRegression.Fit(x, y, Repeat(Normal.FromStandardDeviation(0, 1e7), 3));

        AssertClose(line.Residuals, fit.Residuals, 1e-9);
        var slope = line.ConfidenceIntervalForSlope(1, 0.95);
        Assert.Equal(slope.Lower, fit.Slope(1).Quantile(0.025), 1e-9);
        Assert.Equal(slope.Upper, fit.Slope(1).Quantile(0.975), 1e-9);
        var next = line.PredictionIntervalAt([1, 2, 3], 0.95);
        Assert.Equal(next.Lower, fit.PredictObservation([1, 2, 3]).Quantile(0.025), 1e-9);
        Assert.Equal(next.Upper, fit.PredictObservation([1, 2, 3]).Quantile(0.975), 1e-9);

        // each point against a line through the others, where the miss has Student's t distribution
        var left = fit.LeaveOneOutLogDensities();
        for (var i = 0; i < y.Length; i++)
        {
            var others = LinearRegression.Fit(Without(x, i), [.. y.Where((_, j) => j != i)]);
            var deviation = double.Hypot(others.StandardErrorAt(x.Row(i)), others.ResidualStandardDeviation);
            var t = new StudentT(7).LogDensity((y[i] - others.Predict(x.Row(i))) / deviation);

            Assert.Equal(t - Math.Log(deviation), left[i], 1e-9);
        }
    }

    [Theory]
    [InlineData(1e3, 0.378036200195703)]
    [InlineData(1e6, 0.506160559192744)]
    [InlineData(1e9, 0.607853352592178)]
    [InlineData(1e20, 0.885930047483252)]
    public void StandardDeviation_WhenThePriorIsWideAndThePointsAreFew_GrowsWithThePrior(double width, double expected)
    {
        // four points hardly rule out a large noise, and only the prior keeps the slope within bounds there
        // expected values from mpmath, with 40 digits, by a sum over the noise far beyond where it counts
        var prior = Normal.FromStandardDeviation(0, width);
        var fit = BayesianLinearRegression.Fit([1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8], prior);

        Assert.Equal(expected, fit.Slope(0).StandardDeviation, 1e-11);
    }

    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(8)]
    [InlineData(100)]
    public void Answers_WhenThePriorHasAnyWidth_AgreeWithAnIntegralOverTheSlope(int points)
    {
        var random = new Random(points);
        foreach (var width in new[] { 0.02, 1, 1e3, 1e9 })
        {
            for (var trial = 0; trial < 3; trial++)
            {
                var prior = Normal.FromStandardDeviation(2, width);
                double[] x = StandardNormal.Sample(random, points);
                double[] y = [.. x.Select(value => 5 + 2 * value + StandardNormal.Sample(random))];

                var fit = BayesianLinearRegression.Fit(x, y, prior);
                var (mean, deviation, next, logEvidence) = IntegrateOverSlope(x, y, prior);
                var others = IntegrateOverSlope(x[1..], y[1..], prior).LogMarginalLikelihood;

                Assert.Equal(0, (fit.Slope(0).Mean - mean) / deviation, 1e-10);
                Assert.Equal(1, fit.Slope(0).StandardDeviation / deviation, 1e-10);
                Assert.Equal(1, fit.PredictObservation(3).StandardDeviation / next, 1e-10);
                Assert.Equal(logEvidence, fit.LogMarginalLikelihood, 1e-10);
                Assert.Equal(logEvidence - others, fit.LeaveOneOutLogDensities()[0], 1e-10);
                Assert.InRange(fit.Slope(0).CumulativeProbability(1e12), 1 - 1e-12, 1);
                Assert.InRange(fit.Slope(0).ProbabilityAbove(-1e12), 1 - 1e-12, 1);
            }
        }
    }

    [Theory]
    [InlineData(1, 1e9, 0.3168272264091606, 1.050991384835744)]
    [InlineData(1e9, 1, 0.2074761343425148, 0.4156430584893941)]
    public void StandardDeviation_WhenOneOfTwoPriorsIsWide_AgreesWithMpmath(
        double first, double second, double expectedFirst, double expectedSecond)
    {
        // a sum over the noise with 40 digits, as above
        var x = Matrix<double>.FromColumns(Hours, [0, 1, 1, 0, 1]);
        var priors = new[] { Normal.FromStandardDeviation(0, first), Normal.FromStandardDeviation(0, second) };
        var fit = BayesianLinearRegression.Fit(x, [5.1, 7.2, 9.0, 11.1, 12.3], priors);

        Assert.Equal(expectedFirst, fit.Slope(0).StandardDeviation, 1e-10);
        Assert.Equal(expectedSecond, fit.Slope(1).StandardDeviation, 1e-10);
    }

    [Fact]
    public void Slope_WhenOnePriorIsAMillionTimesWider_StillLearnsTheOther()
    {
        // from x^T * x, rounding would hide the second input, and its slope would keep its prior, -1.96 to 1.96
        // expected values from mpmath as above, once x0 is taken out of x1 and y, because a prior of 1e6 is flat here
        var x = Matrix<double>.FromColumns([1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 1, 0, 1, 0, 0, 1]);
        double[] y = [5.1, 10.2, 12.0, 11.1, 16.3, 15.0, 16.8, 22.1];

        var slope = BayesianLinearRegression.Fit(x, y, [Normal.FromStandardDeviation(0, 1e6), StandardNormal]).Slope(1);

        Assert.Equal(3.0990939641402, slope.Mean, 1e-9);
        Assert.Equal(2.7868256855822, slope.Quantile(0.025), 1e-9);
        Assert.Equal(3.3278830286329, slope.Quantile(0.975), 1e-9);
    }

    [Fact]
    public void Slope_WhenThePriorIsDenied_HasTwoAnswersAndMuchNoise()
    {
        // the points lie along 8, which a prior of 0 +- 1 calls absurd. So the slope is 8 with hardly any noise, or it
        // is small with a noise above 10. Expected values from mpmath, as in the first test
        double[] x = [-1.5, -0.5, 0.5, 1.5];
        double[] y = [-11.9999, -4.00015, 4.00002, 12.00006];

        var fit = BayesianLinearRegression.Fit(x, y, StandardNormal);

        Assert.Equal(0.34829465062767, fit.Slope(0).CumulativeProbability(0), 1e-10);
        Assert.Equal(0.00064613425398332, fit.Slope(0).ProbabilityAbove(7.9), 1e-10);
        Assert.Equal(13.546000423897, fit.NoiseStandardDeviation, 1e-10);
        Assert.Equal(1.0464804241397, fit.Slope(0).StandardDeviation, 1e-10);
        Assert.Equal(-11.774628359729, fit.LogMarginalLikelihood, 1e-10);
    }

    [Fact]
    public void Slope_WhenThePriorAndThePointsAgree_IsJustAsLikelyAboveAsBelow()
    {
        // the points are on y = 2x plus a bend, (x - mean)^2 less its own mean. That does not change the slope of the
        // closest line, so the points say 2, as the prior does. The posterior is then symmetric around 2
        var fits =
            from points in new[] { 4, 5, 8, 20 }
            from bend in new[] { 1e-6, 0.1, 1, 1e6 }
            from width in new[] { 0.01, 1, 100 }
            select (points, bend, width);

        Assert.All(fits, item =>
        {
            var (points, bend, width) = item;
            double[] x = [.. Enumerable.Range(1, points).Select(i => (double)i)];
            double[] squares = [.. x.Select(value => Math.Pow(value - x.Average(), 2))];
            double[] y = [.. x.Zip(squares, (value, square) => 2 * value + bend * (square - squares.Average()))];
            var fit = BayesianLinearRegression.Fit(x, y, Normal.FromStandardDeviation(2, width));
            var slope = fit.Slope(0);

            Assert.Equal(0.5, slope.CumulativeProbability(2), 1e-9);
            foreach (var distance in new[] { 1e-6, 0.01, 1, 100, 1e6, 1e10 })
            {
                var above = slope.ProbabilityAbove(2 + distance);
                var others = slope.CumulativeProbability(2 + distance);

                // a probability is never above 1, not even by the last digit
                Assert.InRange(above, 0, 0.5);
                Assert.InRange(others, 0.5, 1);
                Assert.Equal(1, above + others, 1e-12);
                Assert.Equal(above, slope.CumulativeProbability(2 - distance), 1e-9);
            }

            // 0 times the slope is always 0
            var nothing = fit.Combination([0]);
            Assert.All([0.025, 0.5, 0.975], probability => Assert.Equal(0, nothing.Quantile(probability)));
        });
    }

    [Fact]
    public void LogMarginalLikelihood_WhenASlopeIsAdded_IsTheDensityAtZeroBeforeOverThatAfter()
    {
        // the rule of Savage and Dickey: the Bayes factor for a slope of 0 is density after / density before, at 0
        var x = Matrix<double>.FromColumns([1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 1, 0, 1, 0, 0, 1]);
        double[] y = [5.1, 7.2, 9.0, 11.1, 12.3, 15.0, 16.8, 18.1];
        var priors = new[] { Normal.FromStandardDeviation(1, 2), Normal.FromStandardDeviation(0.5, 1) };

        var both = BayesianLinearRegression.Fit(x, y, priors);
        var first = BayesianLinearRegression.Fit(x.Column(0), y, priors[0]);

        var logFactor = both.Slope(1).LogDensity(0) - priors[1].LogDensity(0);
        Assert.Equal(first.LogMarginalLikelihood - both.LogMarginalLikelihood, logFactor, 1e-10);
    }

    [Fact]
    public void Combination_WhenTwoInputsAreEqual_KnowsTheirSumAndNotTheirDifference()
    {
        // two slopes of 2 with a variance of 1 have a sum of 4 and a difference of 0, both with a variance of 2
        var one = BayesianLinearRegression.Fit(Hours, Marks, Normal.FromVariance(4, 2));
        var two = BayesianLinearRegression.Fit(
            Matrix<double>.FromColumns(Hours, Hours), Marks, Repeat(Normal.FromVariance(2, 1), 2));

        Assert.Equal(one.Slope(0).Quantile(0.9), two.Combination([1, 1]).Quantile(0.9), 1e-12);
        Assert.Equal(0, two.Combination([1, -1]).Mean, 1e-12);
        Assert.Equal(2, two.Combination([1, -1]).Variance, 1e-12);
        Assert.Equal(one.LogMarginalLikelihood, two.LogMarginalLikelihood, 1e-11);
    }

    [Fact]
    public void Combination_WhenEveryWeightIsZero_IsAlwaysZero()
    {
        var nothing = BayesianLinearRegression.Fit(Hours, Marks, StandardNormal).Combination([0]);

        Assert.Equal(0, nothing.Quantile(0.025));
        Assert.Equal(0, nothing.Quantile(0.975));
    }

    [Fact]
    public void Quantile_WhenTheVarianceUnderflows_ThrowsAndDoesNotGiveTheMean()
    {
        // the variance is about 1e-340, which is 0 in doubles
        var tiny = BayesianLinearRegression.Fit(Hours, Marks, StandardNormal).Combination([1e-170]);

        Assert.Throws<CalculationException>(() => tiny.Quantile(0.9));
    }

    [Fact]
    public void Slope_WhenDrawnFromItsPrior_IsInsideA95PercentIntervalIn95Percent()
    {
        var random = new Random(2);
        var prior = Normal.FromStandardDeviation(1, 2);
        var held = 0;
        for (var trial = 0; trial < 2000; trial++)
        {
            var slope = prior.Sample(random);
            double[] x = [1, 2, 3, 4, 5, 6];
            var y = x.Select(v => 10 + slope * v + 3 * StandardNormal.Sample(random)).ToArray();

            var below = BayesianLinearRegression.Fit(x, y, prior).Slope(0).CumulativeProbability(slope);
            if (below is > 0.025 and < 0.975) held++;
        }

        // 95% of 2000 is 1900, with a standard deviation of root(2000 * 0.95 * 0.05) = 10
        Assert.InRange(held, 1860, 1940);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Answers_WhenTheUnitOfYChanges_ChangeWithIt(double unit)
    {
        var fit = BayesianLinearRegression.Fit(Hours, Marks, Normal.FromStandardDeviation(2, 1));
        var other = BayesianLinearRegression.Fit(
            Hours, [.. Marks.Select(mark => mark * unit)], Normal.FromStandardDeviation(2 * unit, unit));

        Assert.Equal(fit.Slope(0).Quantile(0.1), other.Slope(0).Quantile(0.1) / unit, 1e-11);
        Assert.Equal(fit.LeaveOneOutLogDensities()[2], other.LeaveOneOutLogDensities()[2] + Math.Log(unit), 1e-10);
    }

    [Theory]
    [InlineData(1, 3)]
    [InlineData(1e-5, 1000)]
    public void LeaveOneOutLogDensities_WhenAPointAloneDecidesASlope_AsksItsPrior(double noise, double deviation)
    {
        // the only one of its category, 700 above: without it the others say nothing about that slope but its prior
        // rounding leaves about 1e-13 of 1000 at that point, which must not count beside the small noise
        var x = Matrix<double>.FromColumns([1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 1, 0, 0, 0]);
        double[] errors = [0.2, -0.1, 0.3, 0, -0.2, 0.1, 0.2];
        double[] y = [.. errors.Select((error, i) => 1000.3 * (i + 1) + noise * error)];
        y[3] += 700;
        var priors = Repeat(Normal.FromStandardDeviation(0, deviation), 2);

        var fit = BayesianLinearRegression.Fit(x, y, priors);
        var others = BayesianLinearRegression.Fit(Without(x, 3), [.. y.Where((_, i) => i != 3)], priors);

        Assert.Equal(others.PredictObservation(x.Row(3)).LogDensity(y[3]), fit.LeaveOneOutLogDensities()[3], 1e-10);
    }

    [Fact]
    public void LeaveOneOutLogDensities_WhenOnlyTheFarPointRulesOutALargeNoise_CountsItForTheOthers()
    {
        // a prior of 0 +- 1 denies a slope of 8. Twelve points near 0 could also have a small slope and much noise, and
        // only the one at 1000 rules that out. Expected value from mpmath, as the evidence of 13 points over that of 12
        double[] x = [.. Enumerable.Range(1, 12), 1000];
        double[] y = [.. x.Select((value, i) => 8 * value + i % 3 - 1)];

        var left = BayesianLinearRegression.Fit(x, y, StandardNormal).LeaveOneOutLogDensities();

        Assert.Equal(-5.36189309207805, left[12], 1e-10);
    }

    [Theory]
    [InlineData(500, -14.5527374124042)]
    [InlineData(1000, -15.2558601526505)]
    public void LeaveOneOutLogDensities_WhenThePriorDoesNotFitTheOthers_CountsTheirLargeNoise(
        double far, double expected)
    {
        // here the far point makes a noise above 1 less than e^-30 as likely, and without it that is the likeliest
        // expected values from mpmath, as above
        double[] x = [.. Enumerable.Range(1, 20), far];
        double[] y = [.. x.Select((value, i) => 8 * value + 0.1 * (i % 3 - 1))];

        var left = BayesianLinearRegression.Fit(x, y, Normal.FromStandardDeviation(0, 0.5)).LeaveOneOutLogDensities();

        Assert.Equal(expected, left[20], 1e-10);
    }

    [Theory]
    [InlineData(3, 1e6, 1, -13.0740280376342)]
    [InlineData(6, 1e6, 1, -11.5619250804918)]
    [InlineData(6, 1e8, 1, -16.1670989218584)]
    [InlineData(6, 1e6, 1e-5, -0.0505309430780938)]
    [InlineData(6, 130, 1e-3, 4.32027371877632)]
    [InlineData(6, 1000, 1e-5, 6.86090673291143)]
    public void LeaveOneOutLogDensities_WhenAPointIsVeryFar_AgreesWithMpmath(
        int near, double far, double scale, double expected)
    {
        double[] errors = [0.1, -0.2, 0.1, 0, 0.2, -0.1, 0.1];
        double[] x = [.. Enumerable.Range(1, near), far];
        double[] y = [.. x.Select((value, i) => 2 * value + scale * errors[i])];

        var left = BayesianLinearRegression.Fit(x, y, Normal.FromStandardDeviation(2, 1)).LeaveOneOutLogDensities();

        Assert.Equal(expected, left[near], 1e-10);
    }

    [Theory]
    [InlineData(0.1, -101.773240294878)]
    [InlineData(1e-3, -134.009445425097)]
    [InlineData(1e-5, -166.245636847062)]
    public void LeaveOneOutLogDensities_WhenAPointIsFarAboveTheLine_AgreesWithMpmath(double scale, double expected)
    {
        // one point is 10,000 above the others, whose own errors are up to 1e9 times smaller
        double[] errors = [0.1, -0.2, 0.1, 0, 0.2, -0.1, 0.1, 0.1, -0.2, 0.1];
        double[] y = [.. errors.Select((error, i) => 2 * (i + 1) + scale * error + (i == 5 ? 1e4 : 0))];

        double[] x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        var left = BayesianLinearRegression.Fit(x, y, Normal.FromVariance(2, 1)).LeaveOneOutLogDensities();

        Assert.Equal(expected, left[5], 1e-9);
    }

    [Theory]
    [InlineData(1, 0, 0)]
    [InlineData(1, 1e2, 0)]
    [InlineData(1, 1e3, 0)]
    [InlineData(12, 0, 0)]
    [InlineData(12, 1e2, 0)]
    [InlineData(1, 0, 1e2)]
    public void LeaveOneOutLogDensities_WhenThereIsOneInput_AgreesWithAnIntegralOverTheSlope(
        double slope, double far, double above)
    {
        // the evidence of all points over that of the others. A prior of 1 +- 1 does not fit a slope of 12
        var random = new Random(4);
        var prior = Normal.FromVariance(1, 1);
        foreach (var points in new[] { 4, 5, 9 })
        {
            double[] x = StandardNormal.Sample(random, points);
            x[1] += far;
            double[] y = [.. x.Select(value => 5 + slope * value + 0.3 * StandardNormal.Sample(random))];
            y[2] += above;

            var left = BayesianLinearRegression.Fit(x, y, prior).LeaveOneOutLogDensities();

            var all = IntegrateOverSlope(x, y, prior).LogMarginalLikelihood;
            for (var i = 0; i < points; i++)
            {
                var others = IntegrateOverSlope(Without(x, i), Without(y, i), prior).LogMarginalLikelihood;
                Assert.Equal(all - others, left[i], 1e-9);
            }
        }
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(1, 1e2)]
    [InlineData(1, 1e4)]
    [InlineData(1, 1e7)]
    [InlineData(12, 0)]
    public void LeaveOneOutLogDensities_WhenThereAreSeveralInputs_AgreesWithAFitOfTheOthers(double slope, double far)
    {
        var random = new Random(5);
        foreach (var (points, inputs) in new[] { (6, 2), (12, 2), (7, 3), (15, 3), (150, 3) })
        {
            var x = Matrix<double>.Create(points, inputs, (_, _) => StandardNormal.Sample(random));
            x[1, 0] += far;
            double[] y = [.. Enumerable.Range(0, points).Select(
                i => 5 + slope * x.Row(i).ToArray().Sum() + 0.3 * StandardNormal.Sample(random))];
            var priors = Repeat(Normal.FromVariance(1, 1), inputs);

            var fit = BayesianLinearRegression.Fit(x, y, priors);
            var left = fit.LeaveOneOutLogDensities();

            for (var i = 0; i < Math.Min(points, 15); i++)
            {
                var others = BayesianLinearRegression.Fit(Without(x, i), Without(y, i), priors);

                // at 1e7 the slopes times x are rounded by 1e-9, which counts for more where few points are left
                Assert.Equal(others.PredictObservation(x.Row(i)).LogDensity(y[i]), left[i], 1e-7);
                Assert.Equal(fit.LogMarginalLikelihood - others.LogMarginalLikelihood, left[i], 1e-7);
            }
        }
    }

    [Fact]
    public void LeaveOneOutLogDensities_WhenXAndYChangeAfterTheFit_IsNotAffected()
    {
        var x = Matrix<double>.FromColumns([1, 2, 3, 4, 5, 1e6]);
        double[] y = [2.1, 3.9, 6.2, 7.8, 10.1, 2e6];
        var fit = BayesianLinearRegression.Fit(x, y, [StandardNormal]);
        var before = fit.LeaveOneOutLogDensities();

        x[0, 0] = 100;
        y[0] = 100;

        AssertClose(before, fit.LeaveOneOutLogDensities(), 0);
    }

    [Fact]
    public void Fit_WhenThePointsAreOnALine_Throws()
    {
        var prior = Normal.FromStandardDeviation(1, 1);

        var error = Assert.Throws<CalculationException>(
            () => BayesianLinearRegression.Fit([1, 2, 3, 4, 5], [0.3, 0.5, 0.7, 0.9, 1.1], prior));
        Assert.Contains("size of the noise", error.Message);
        Assert.Throws<CalculationException>(() => BayesianLinearRegression.Fit(Hours, [7, 7, 7, 7, 7], prior));

        // with several inputs the rounding is larger
        var random = new Random(3);
        for (var trial = 0; trial < 50; trial++)
        {
            var x = Matrix<double>.Create(100, 10, (_, _) => 10 * random.NextDouble());
            var y = Enumerable.Range(0, 100).Select(i => 2 + 0.3 * x[i, 0] + 0.1 * x[i, 1] + 0.7 * x[i, 2]).ToArray();
            Assert.Throws<CalculationException>(() => BayesianLinearRegression.Fit(x, y, Repeat(prior, 10)));
        }

        // only the last one is off, so the others give it no density
        var oneOff = BayesianLinearRegression.Fit(Hours, [1, 2, 3, 4, 9], prior);
        error = Assert.Throws<CalculationException>(oneOff.LeaveOneOutLogDensities);
        Assert.StartsWith("Without point 4", error.Message);
    }

    [Fact]
    public void Fit_WhenAPriorIsSoWideThatRoundingHidesTheOthers_NamesIt()
    {
        var x = Matrix<double>.FromColumns(Hours, [0, 1, 1, 0, 1]);

        var error = Assert.Throws<CalculationException>(
            () => BayesianLinearRegression.Fit(x, Marks, [Normal.FromStandardDeviation(0, 1e20), StandardNormal]));

        Assert.StartsWith("slopes[0]", error.Message);
    }

    [Fact]
    public void Fit_WhenArgumentsAreWrong_SaysWhich()
    {
        var x = Matrix<double>.Create(5, 3, (i, j) => i * j);

        var tooFew = Assert.Throws<ArgumentException>(
            () => BayesianLinearRegression.Fit(x, Marks, Repeat(StandardNormal, 3)));
        Assert.StartsWith("x has 5 points, but needs at least 6", tooFew.Message);

        Assert.Throws<ArgumentException>("y", () => BayesianLinearRegression.Fit(Hours, [1, 2], StandardNormal));
        Assert.Throws<ArgumentException>("slopes", () => BayesianLinearRegression.Fit(x, Marks, [StandardNormal]));
        Assert.Throws<ArgumentException>(
            "slopes", () => BayesianLinearRegression.Fit(Hours, Marks, Normal.FromVariance(2, 0)));
        Assert.Throws<ArgumentException>(
            "x", () => BayesianLinearRegression.Fit([1, 2, double.NaN, 4, 5], Marks, StandardNormal));

        var fit = BayesianLinearRegression.Fit(Hours, Marks, StandardNormal);
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.Slope(1));
        Assert.Throws<ArgumentException>("weights", () => fit.Combination([1, 2]));
        Assert.Throws<ArgumentException>("x", () => fit.Predict([1, 2]));
    }

    /// <summary>
    /// The other order of the two integrals. That over the noise is known: with the sum of squares r around a line of
    /// slope b, it goes as (r / 2)^(-d / 2) for d = n - 1, and noise^2 has the mean r / (d - 2).
    /// </summary>
    private static (double Mean, double Deviation, double NextDeviation, double LogMarginalLikelihood)
        IntegrateOverSlope(double[] x, double[] y, Normal prior)
    {
        var (meanX, meanY, d) = (x.Average(), y.Average(), x.Length - 1);
        var spread = x.Sum(value => (value - meanX) * (value - meanX));
        var closest = x.Zip(y, (a, b) => (a - meanX) * (b - meanY)).Sum() / spread;
        var smallest = x.Zip(y, (a, b) => Math.Pow(b - meanY - closest * (a - meanX), 2)).Sum();

        // b = closest + scale * sinh(u) has small steps near the closest slope and reaches a prior of any width
        const double step = 1.0 / 512;
        var scale = Math.Sqrt(smallest / spread);
        var nodes = Enumerable.Range(-30 * 512, 60 * 512).Select(i =>
        {
            var b = closest + scale * Math.Sinh(i * step);
            var r = smallest + spread * (b - closest) * (b - closest);
            return (b, r, Log: prior.LogDensity(b) - d / 2.0 * Math.Log(r / 2) + Math.Log(scale * Math.Cosh(i * step)));
        }).ToArray();
        var largest = nodes.Max(node => node.Log);
        var total = nodes.Sum(node => Math.Exp(node.Log - largest));
        double Mean(Func<double, double, double> value) =>
            nodes.Sum(node => Math.Exp(node.Log - largest) / total * value(node.b, node.r));

        var mean = Mean((b, _) => b);
        var variance = Mean((b, _) => (b - mean) * (b - mean));
        var next = (1 + 1.0 / x.Length) * Mean((_, r) => r / (d - 2)) + (3 - meanX) * (3 - meanX) * variance;
        var logEvidence = largest + Math.Log(total * step / 2) + GammaFunction.Log(d / 2.0)
            - (d * Math.Log(2 * Math.PI) + Math.Log(x.Length)) / 2;

        return (mean, Math.Sqrt(variance), Math.Sqrt(next), logEvidence);
    }

    private static Normal[] Repeat(Normal prior, int count) => [.. Enumerable.Repeat(prior, count)];

    private static double[] Without(double[] values, int index) => [.. values.Where((_, i) => i != index)];

    private static Matrix<double> Without(Matrix<double> x, int row) =>
        Matrix<double>.Create(x.Rows - 1, x.Columns, (i, j) => x[i < row ? i : i + 1, j]);
}
