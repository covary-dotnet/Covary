using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;
using Covary.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses.Tests;

public class PosteriorTests
{
    [Fact]
    public void Predict_WhenMeanIsConstant_ShiftsPredictionAndPreservesVariance()
    {
        var kernel = new Rbf(1, 2);
        var model = new GaussianProcess(kernel, 0.1, new ConstantMean(-3));
        var expected = new GaussianProcess(kernel, 0.1).Fit([0, 1], [1, -2]).Predict(0.25);

        var prediction = model.Fit([0, 1], [-2, -5]).Predict(0.25);

        Assert.Equal(expected.Mean - 3, prediction.Mean, precision: 12);
        Assert.Equal(expected.Variance, prediction.Variance, precision: 12);
    }

    [Fact]
    public void Predict_WhenObservationsFollowTheMean_ReturnsTheMeanBetweenPoints()
    {
        var model = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(2, 3));

        var posterior = model.Fit([0, 1, 2], [3, 5, 7]);

        Assert.Equal(4, posterior.Predict(0.5).Mean, precision: 12);
    }

    [Fact]
    public void Predict_WhenFarFromRbfObservations_ReturnsLinearMeanAtQuery()
    {
        var model = new GaussianProcess(new Rbf(1, 2), 0.1, new LinearMean(2, 3));

        var prediction = model.Fit([0, 1], [4, 5]).Predict(20);

        Assert.Equal(43, prediction.Mean, precision: 12);
        Assert.Equal(2, prediction.Variance, precision: 12);
    }

    [Theory]
    [InlineData(0, 1.013425787821, 0.086937737258)]
    [InlineData(0.5, 1.551387719105, 0.087270095455)]
    [InlineData(1, 1.810778952778, 0.086937737258)]
    [InlineData(2, 1.129513838057, 0.613783979122)]
    [InlineData(10, 0, 1)]
    public void Predict_WhenGivenWorkedExample_ReturnsExpectedMeanAndVariance(double x, double mean, double variance)
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        var prediction = gp.Fit([0, 1], [1, 2]).Predict(x);

        // Ky = [1.1 a; a 1.1] with a = exp(-1/2) = 0.606531, so alpha = Ky^-1 * [1, 2] = [-0.134258, 1.892210]
        // mean = k^T * alpha. At 0, k = [1, a], so mean = -0.134258 + 0.606531 * 1.892210 = 1.013426
        // variance = 1 - k^T * Ky^-1 * k. At 0 it is 1 - (1.1 - 0.9 * a^2) / (1.21 - a^2) = 1 - 0.768909 / 0.842121
        Assert.Equal(mean, prediction.Mean, precision: 10);
        Assert.Equal(variance, prediction.Variance, precision: 10);
    }

    [Fact]
    public void Predict_WhenNoiseIsTiny_ReturnsTheObservations()
    {
        double[] x = [0, 1, 2.5];
        double[] y = [1, -2, 3];
        var posterior = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 1e-10).Fit(x, y);

        for (var i = 0; i < x.Length; i++)
        {
            var prediction = posterior.Predict(x[i]);

            Assert.Equal(y[i], prediction.Mean, precision: 6);
            Assert.Equal(0, prediction.Variance, precision: 6);
        }
    }

    [Fact]
    public void Predict_WhenFarFromData_ReturnsPrior()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 4), noiseVariance: 0.1);

        var prediction = gp.Fit([0, 1], [5, 6]).Predict(100);

        Assert.Equal(0, prediction.Mean, precision: 12);
        Assert.Equal(4, prediction.Variance, precision: 12);
        Assert.Equal(2, prediction.StandardDeviation, precision: 12);
    }

    [Fact]
    public void Predict_WhenObservationIsAdded_ReturnsNoLargerVariance()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);
        var before = gp.Fit([0, 1], [1, 2]);
        var after = gp.Fit([0, 1, 3], [1, 2, 0]);

        for (var x = -2.0; x <= 5; x += 0.25)
        {
            Assert.True(after.Predict(x).Variance <= before.Predict(x).Variance + 1e-12);
        }
    }

    [Fact]
    public void Predict_WhenInputArrayChangesAfterFit_ReturnsSamePrediction()
    {
        double[] x = [0, 1];
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);
        var posterior = gp.Fit(x, [1, 2]);
        var before = posterior.Predict(0.5);

        x[0] = 50;

        Assert.Equal(before, posterior.Predict(0.5));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Predict_WhenPointIsNotFinite_ThrowsArgumentException(double x)
    {
        var posterior = new GaussianProcess(new Rbf(1, 1), 0.1).Fit([0], [1]);

        Assert.Throws<ArgumentException>("x", () => posterior.Predict(x));
    }

    [Fact]
    public void Predict_WhenTimestampsAreScaled_FollowsTheObservations()
    {
        // ten observations a minute apart, in seconds since 1970, rising steadily from 1500 to 1590
        double[] time = [.. Enumerable.Range(0, 10).Select(i => 1.7e9 + 60 * i)];
        double[] value = [.. Enumerable.Range(0, 10).Select(i => 1500.0 + 10 * i)];
        var timeScale = Scaling.Fit(time);
        var valueScale = Scaling.Fit(value);

        var posterior = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01)
            .Fit(timeScale.Apply(time), valueScale.Apply(value));
        double Predict(double seconds) => valueScale.Undo(posterior.Predict(timeScale.Apply(1.7e9 + seconds)).Mean);

        // halfway, each observation below 1545 is matched by one as far above it on the other side
        Assert.Equal(1545, Predict(270), precision: 9);

        // a model that ignored the times would give the average, 1545, everywhere, so check where the line is at 1515
        // the model allows for noise, so it only comes close
        Assert.Equal(1515, Predict(90), tolerance: 2);
    }

    [Fact]
    public void Predict_WhenObservationIsExact_IsAlmostCertain()
    {
        var posterior = new GaussianProcess(new Rbf(lengthScale: 1, variance: 3), noiseVariance: 0).Fit([0], [1]);

        // for noise s, the variance is 3 - 3^2 / (3 + s), or about s. Rounding alone makes s = 2.2e-15 * 3
        Assert.Equal(6.6e-15, posterior.Predict(0).Variance, tolerance: 1e-15);
        Assert.Equal(1, posterior.Predict(0).Mean, tolerance: 1e-14);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1 << 20)] // the rounding errors grow with the prior variance
    public void Predict_WhenExactObservationsAreClose_AllowsForRounding(double variance)
    {
        double[] x = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];
        var posterior = new GaussianProcess(new Rbf(1, variance), noiseVariance: 0).Fit(x, [.. x.Select(Math.Sin)]);

        var prediction = posterior.Predict(0.7);

        // from python-flint with 300 digits, for the noise that Fit uses. With no noise at all it is 2.8e-8
        Assert.Equal(1.541e-6, prediction.Variance / variance, tolerance: 1e-7);
        Assert.Equal(Math.Sin(0.7), prediction.Mean, tolerance: 1e-3);
    }

    [Fact]
    public void Predict_WhenManyObservationsAreExact_IsNeverCertain()
    {
        double[] x = [.. Enumerable.Range(0, 25).Select(i => i / 4.0)];
        var posterior = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0).Fit(x, [.. x.Select(Math.Sin)]);

        var between = posterior.Predict(1.1);
        var beyond = posterior.Predict(6.5);

        // the deviations are from python-flint with 300 digits, for the noise that Fit uses, 25 * 5 * 2.2e-15
        Assert.Equal(Math.Sin(1.1), between.Mean, 2 * between.StandardDeviation);
        Assert.Equal(4.62e-7, between.StandardDeviation, tolerance: 2e-8);
        Assert.Equal(Math.Sin(6.5), beyond.Mean, 2 * beyond.StandardDeviation);
        Assert.Equal(0.003257, beyond.StandardDeviation, tolerance: 1e-4);
    }

    [Fact]
    public void Predict_WhenALineIsFarFromItsCenter_AllowsForRounding()
    {
        // 400 readings of y = x, each 4 too low or too high, a million away from the center
        // the prior variance is 1e12 there, so rounding makes far more noise than the 0.001 of the model
        double[] x = [.. Enumerable.Range(0, 400).Select(i => 1e6 + i)];
        double[] y = [.. Enumerable.Range(0, 400).Select(i => x[i] + (i % 2 == 0 ? -4 : 4))];

        var prediction = new GaussianProcess(new Linear(1, 1, center: 0), noiseVariance: 0.001)
            .Fit(x, y).Predict(1e6 + 100.5);

        // from python-flint with 300 digits, for the noise that Fit uses. The noise of the model alone gives 0.0016
        Assert.Equal(1e6 + 100.5, prediction.Mean, prediction.StandardDeviation);
        Assert.Equal(0.21, prediction.StandardDeviation, tolerance: 0.01);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-6)]
    public void Predict_WhenACorrelationIsAboveOne_ThrowsCalculationException(double variance)
    {
        // no two values can have a correlation of 1.01
        // the variance left at 1 is 1 - 1.01^2 = -0.0201 times the prior's, too far below 0 to be rounding
        var kernel = new FunctionKernel((x1, x2) => x1 == x2 ? variance : 1.01 * variance);
        var posterior = new GaussianProcess(kernel, noiseVariance: 0).Fit([0], [0]);

        Assert.Throws<CalculationException>(() => posterior.Predict(1));
    }

    [Fact]
    public void Predict_WhenExactObservationsAlmostTouch_LearnsLittleElsewhere()
    {
        double[] x = [0, 1e-5, 2e-5];

        // to a double, points this close are nearly one point, so far away the curve could be almost anywhere
        // one observation at 0 leaves a variance of 1 - exp(-1.4^2) there, and the slope between them a little less
        var exact = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0).Fit(x, [.. x.Select(Math.Sin)]);
        var prediction = exact.Predict(1.4);

        Assert.InRange(prediction.Variance, 0.3, 1 - Math.Exp(-1.96));
        Assert.Equal(Math.Sin(1.4), prediction.Mean, 2 * prediction.StandardDeviation);
    }

    [Theory]
    [InlineData(0, 10, 1e308)] // the function is known almost exactly, but its value is 10 * 1e308
    [InlineData(1e308, 1.7e308, 1e200)] // the mean is about 1.7e200, but the variance is (1e200)^2
    public void Predict_WhenPredictionOverflows_ThrowsNamingThePoint(double noiseVariance, double y, double x)
    {
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance).Fit([1], [y]);

        var exception = Assert.Throws<CalculationException>(() => posterior.Predict(x));

        Assert.Contains($"at {x} ", exception.Message);
    }

    [Fact]
    public void Predict_WhenCovarianceWithAnObservationOverflows_ThrowsNamingThePoint()
    {
        // the covariance of the two points is 1e150 * 1e200, which is past the largest double
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 1).Fit([1e150], [1e150]);

        var exception = Assert.Throws<CalculationException>(() => posterior.Predict(1e200));

        Assert.Contains($"at {1e200} ", exception.Message);
    }

    [Fact]
    public void PredictObservation_WhenFarFromData_AddsObservationNoiseToThePriorVariance()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 0.4), noiseVariance: 0.25, new ConstantMean(3));

        var prediction = gp.Fit([0, 1], [5, 6]).PredictObservation(100);

        // variance = 0.4 + 0.25 = 0.65
        Assert.Equal(3, prediction.Mean, precision: 12);
        Assert.Equal(0.65, prediction.Variance, precision: 12);
    }

    [Fact]
    public void PredictObservation_WhenNoiseOverflowsTheVariance_ThrowsNamingThePoint()
    {
        // variance = (1.3e154)^2 = 1.69e308, and the noise takes it past the largest double, about 1.8e308
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 1e308).Fit([1], [1]);

        var exception = Assert.Throws<CalculationException>(() => posterior.PredictObservation(1.3e154));

        Assert.Contains($"at {1.3e154} ", exception.Message);
    }

    [Fact]
    public void PredictObservation_WhenDataComesFromModel_CoversNewObservations()
    {
        const int Trials = 2000;
        const double NoiseVariance = 0.25;
        var random = new Random(1);
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), NoiseVariance);

        // the last point is where the new observation is made
        double[] x = [0, 0.5, 1.2, 2, 3, 3.4, 1.6];
        var prior = gp.Prior(x);
        var noise = Normal.FromVariance(0, NoiseVariance);

        var covered = 0;
        for (var trial = 0; trial < Trials; trial++)
        {
            var values = prior.Sample(random);
            double[] observations = [.. x.Select((_, i) => values[i] + noise.Sample(random))];
            var prediction = gp.Fit(x[..^1], observations[..^1]).PredictObservation(x[^1]);

            if (Math.Abs(observations[^1] - prediction.Mean) <= 1.96 * prediction.StandardDeviation) covered++;
        }

        // every trial is a new function, so the trials are independent and each is covered with probability 0.95
        // the proportion covered has standard deviation sqrt(0.95 * 0.05 / 2000) = 0.0049. Allow 4 of those
        Assert.Equal(0.95, (double)covered / Trials, tolerance: 0.02);
    }

    [Fact]
    public void ScoreGradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        var gradient = gp.Fit([0, 1], [1, 2]).ScoreGradient();

        // Ky and alpha are those of the worked example for Predict, with det(Ky) = 0.842121
        // entry (i, j) of Ky has weight 1/2 * (alpha_i * alpha_j - Ky^-1_{i,j}), times the derivative of that entry
        // the two on the diagonal add to 1/2 * (alpha_0^2 + alpha_1^2) - 1.1 / 0.842121 = 0.493017
        // the two off it add to alpha_0 * alpha_1 + a / 0.842121 = 0.466198
        Assert.Equal(3, gradient.Length);
        Assert.Equal(0.282763327781, gradient[0], precision: 10); // log lengthScale only changes a: 0.466198 * a
        Assert.Equal(0.775779878085, gradient[1], precision: 10); // log variance: 0.493017 * 1 + 0.466198 * a
        Assert.Equal(0.049301655030, gradient[2], precision: 10); // log noise: 0.493017 * 0.1
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ScoreGradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(bool useLinearMean)
    {
        var mean = useLinearMean ? new LinearMean(-2, 3) : null;
        double[] x = [0, 0.4, 1.1, 3, 3.2];
        double[] y = [1, -2, 0.5, 4, 3];
        var logSettings = Vector<double>.From([Math.Log(1.5), Math.Log(2), Math.Log(0.3)]);

        Posterior Fit(Vector<double> logs) =>
            new GaussianProcess(new Rbf(Math.Exp(logs[0]), Math.Exp(logs[1])), Math.Exp(logs[2]), mean).Fit(x, y);

        GradientCheck.MatchesNudges(
            logs => Fit(logs).LogMarginalLikelihood,
            logSettings,
            Fit(logSettings).ScoreGradient());
    }

    [Theory]
    [InlineData(0.25, 0.25)]
    [InlineData(1e-20, 7.04e-14)]
    [InlineData(0, 7.04e-14)]
    public void NoiseVariances_WhenRoundingMakesMore_AreThatOfRounding(double given, double used)
    {
        // for 4 observations rounding is 10 * 4 * root(4) * 2.2e-16 = 1.76e-14 of the variance, which is 4
        var posterior = new GaussianProcess(new Rbf(1, 4), given).Fit([0, 1, 2, 3], [0, 1, 1, 0]);

        Assert.All(posterior.NoiseVariances.ToArray(), noise => Assert.Equal(1, noise / used, precision: 12));
    }

    [Fact]
    public void NoiseVariances_WithStandardErrors_AddTheirSquares()
    {
        var posterior = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0.5).Fit([0, 1], [1, 2], [1, 3]);

        Assert.Equal([1.5, 9.5], posterior.NoiseVariances.ToArray());
    }

    [Fact]
    public void ScoreGradient_WhenRoundingMakesTheNoise_FollowsTheKernel()
    {
        // the noise that Fit adds is a share of the variance v, so Ky = v * C, where C does not depend on v
        // then the score is -1/2 * (r^T * C^-1 * r / v + n * log(v)) and terms without v
        // so its derivative for log(v) is 1/2 * (r^T * alpha - n), and the noise of the model changes nothing
        double[] x = [.. Enumerable.Range(0, 25).Select(i => i / 4.0)];
        var y = Vector<double>.Create(25, i => Math.Sin(x[i]));
        var posterior = new GaussianProcess(new Rbf(1, 1), noiseVariance: 1e-20).Fit(x, y);

        var gradient = posterior.ScoreGradient();

        Assert.Equal((y.Dot(posterior.Alpha) - 25) / 2, gradient[1], tolerance: 0.1);
        Assert.Equal(0, gradient[2]);
    }

    [Fact]
    public void ScoreGradient_WhenLengthScaleIsFixed_ReturnsVarianceAndNoiseGradients()
    {
        double[] x = [0, 0.4, 1.1];
        double[] y = [1, -2, 0.5];

        // the custom kernel is an Rbf with its length scale fixed at 1
        var expected = new GaussianProcess(new Rbf(1, 3), 0.2).Fit(x, y).ScoreGradient();
        var gradient = new GaussianProcess(new FixedLengthScaleRbf(3), 0.2).Fit(x, y).ScoreGradient();

        Assert.Equal(2, gradient.Length);
        Assert.Equal(expected[1], gradient[0], precision: 12);
        Assert.Equal(expected[2], gradient[1], precision: 12);
    }
}
