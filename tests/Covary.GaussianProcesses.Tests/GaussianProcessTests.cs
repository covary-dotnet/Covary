using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;

namespace Covary.GaussianProcesses.Tests;

public class GaussianProcessTests
{
    [Fact]
    public void Fit_WhenMeanIsOmitted_MatchesExplicitZeroMean()
    {
        var kernel = new Rbf(1, 2);
        var model = new GaussianProcess(kernel, 0.1);
        var expected = new GaussianProcess(kernel, 0.1, new ZeroMean()).Fit([0, 1], [4, 5]);

        var posterior = model.Fit([0, 1], [4, 5]);

        Assert.IsType<ZeroMean>(model.Mean);
        Assert.Equal(expected.LogMarginalLikelihood, posterior.LogMarginalLikelihood);
        Assert.Equal(expected.Predict(0.5), posterior.Predict(0.5));
    }

    [Fact]
    public void Fit_WhenGivenLinearMean_ScoresResiduals()
    {
        var kernel = new Rbf(1, 2);
        var model = new GaussianProcess(kernel, 0.1, new LinearMean(2, 3));
        var expected = new GaussianProcess(kernel, 0.1).Fit([0, 1, 2], [1, 0, -1]);

        var posterior = model.Fit([0, 1, 2], [4, 5, 6]);

        Assert.Equal(expected.LogMarginalLikelihood, posterior.LogMarginalLikelihood, precision: 12);
    }

    [Fact]
    public void WithLogSettings_WhenMeanIsFixed_PreservesMeanAndOnlyTunesKernelAndNoise()
    {
        var mean = new LinearMean(-2, 3);
        var model = new GaussianProcess(new Rbf(1, 2), 0.1, mean);
        var settings = new GaussianProcess(new Rbf(0.5, 4), 0.25).LogSettings;

        var updated = model.WithLogSettings(settings);

        Assert.Equal([0, Math.Log(2), Math.Log(0.1)], model.LogSettings.AsSpan().ToArray());
        Assert.Same(mean, updated.Mean);
        Assert.Equal(settings.AsSpan().ToArray(), updated.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void LogSettings_WhenCalled_ReturnsKernelSettingsThenLogNoiseVariance()
    {
        var gp = new GaussianProcess(new Rbf(1.5, 2), 0.3);

        Assert.Equal([Math.Log(1.5), Math.Log(2), Math.Log(0.3)], gp.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void LogSettings_WhenNoiseIsZero_RejectsLogTransformButAllowsFit()
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0);

        Assert.Throws<InvalidOperationException>(() => gp.LogSettings);
        Assert.Equal(2, gp.Fit([0], [2]).Predict(0).Mean, precision: 12);
    }

    [Fact]
    public void WithLogSettings_WhenGivenOwnSettings_PreservesLikelihood()
    {
        var gp = new GaussianProcess(new Rbf(1.5, 2), 0.3);
        var rebuilt = gp.WithLogSettings(gp.LogSettings);

        Assert.Equal(gp.Fit([0, 1], [1, 2]).LogMarginalLikelihood,
            rebuilt.Fit([0, 1], [1, 2]).LogMarginalLikelihood, precision: 12);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(1000)]
    [InlineData(-1000)]
    public void WithLogSettings_WhenNoiseIsNotRepresentable_ThrowsArgumentOutOfRangeException(double logNoise)
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1);

        Assert.Throws<ArgumentOutOfRangeException>(
            "logSettings", () => gp.WithLogSettings(Vector<double>.From([0, 0, logNoise])));
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_ReturnsExpectedAlpha()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        var posterior = gp.Fit([0, 1], [1, 2]);

        // Ky = [1.1 a; a 1.1] with a = exp(-1/2), so Ky^-1 = [1.1 -a; -a 1.1] / (1.21 - a^2)
        // alpha = Ky^-1 * [1, 2] = [1.1 - 2a, 2.2 - a] / (1.21 - a^2)
        var a = Math.Exp(-0.5);
        Assert.Equal(2, posterior.Alpha.Length);
        Assert.Equal((1.1 - 2 * a) / (1.21 - a * a), posterior.Alpha[0], precision: 12);
        Assert.Equal((2.2 - a) / (1.21 - a * a), posterior.Alpha[1], precision: 12);
    }

    [Fact]
    public void Fit_WhenObservationsAreNoisy_ReturnsAlphaThatSolvesKy()
    {
        const double noise = 0.3;
        var kernel = new Rbf(lengthScale: 1.5, variance: 2);
        double[] x = [0, 0.4, 1.1, 3, 3.2];
        double[] y = [1, -2, 0.5, 4, 3];

        var alpha = new GaussianProcess(kernel, noise).Fit(x, y).Alpha;

        // (K + noise * I) * alpha = y
        for (var i = 0; i < x.Length; i++)
        {
            var sum = noise * alpha[i];
            for (var j = 0; j < x.Length; j++)
            {
                sum += kernel.Covariance(x[i], x[j]) * alpha[j];
            }

            Assert.Equal(y[i], sum, precision: 10);
        }
    }

    [Fact]
    public void Fit_WhenTwoObservationsShareAnInput_ReturnsExpectedAlpha()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        var alpha = gp.Fit([0, 0], [1, 3]).Alpha;

        // Ky = [1.1 1; 1 1.1]. Adding the two rows of Ky * alpha = y gives 2.1 * (alpha_0 + alpha_1) = 1 + 3
        Assert.Equal(4 / 2.1, alpha[0] + alpha[1], precision: 10);
    }

    [Fact]
    public void Fit_WhenXAndYLengthsDiffer_ThrowsArgumentException()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        Assert.Throws<ArgumentException>(() => gp.Fit([0, 1, 2], [1, 2]));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Fit_WhenObservationIsNotFinite_ThrowsNamingItsPosition(double bad)
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1);

        var badX = Assert.Throws<ArgumentException>("x", () => gp.Fit([0, bad, 2], [1, 2, 3]));
        var badY = Assert.Throws<ArgumentException>("y", () => gp.Fit([0, 1, 2], [1, 2, bad]));

        Assert.Contains("x[1]", badX.Message);
        Assert.Contains("y[2]", badY.Message);
    }

    [Fact]
    public void Fit_WhenThereAreNoObservations_ThrowsArgumentException()
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1);

        Assert.Throws<ArgumentException>("x", () => gp.Fit(Array.Empty<double>(), []));
    }

    [Theory]
    [InlineData(-0.5)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenNoiseVarianceIsInvalid_ThrowsArgumentOutOfRangeException(double noiseVariance)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "noiseVariance", () => new GaussianProcess(new Rbf(1, 1), noiseVariance));
    }

    [Fact]
    public void Constructor_WhenKernelIsNull_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>("kernel", () => new GaussianProcess(null!, 0.1));
    }

    [Fact]
    public void Fit_WhenMeanIsNotFiniteAtAnObservation_ThrowsNamingItsPosition()
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(1e308, 0));

        // 1e308 * 10 overflows to infinity
        var exception = Assert.Throws<CalculationException>(() => gp.Fit([0, 10], [1, 2]));

        Assert.Contains("x[1]", exception.Message);
    }

    [Fact]
    public void FitAndPrior_WhenAPointAndAMeanAreNotFinite_ReportThePointFirst()
    {
        // the mean overflows at the first point, but the NaN in the second is the caller's mistake
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(1e308, 0));

        Assert.Throws<ArgumentException>("x", () => gp.Fit([10, double.NaN], [1, 2]));
        Assert.Throws<ArgumentException>("y", () => gp.Fit([10, 0], [1, double.NaN]));
        Assert.Throws<ArgumentException>("points", () => gp.Prior([10, double.NaN]));
    }

    [Fact]
    public void Fit_WhenCovarianceIsNotFinite_ThrowsNamingBothPoints()
    {
        var gp = new GaussianProcess(new LineThroughZero(), 0.1);

        // 1e154 * 1e154 still fits in a double, but 1e155 * 1e154 does not
        var exception = Assert.Throws<CalculationException>(() => gp.Fit([1e154, 1e155], [1, 2]));

        Assert.Contains("x[1] and x[0]", exception.Message);
    }

    [Fact]
    public void Fit_WhenRepeatedObservationsHaveNoNoise_ThrowsAskingForNoise()
    {
        // an exact function cannot be both 1 and 2 at the same x
        var exact = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0);
        var noisy = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0.1);

        var exception = Assert.Throws<CalculationException>(() => exact.Fit([0, 0], [1, 2]));

        Assert.Contains("far from what the model expects", exception.Message);
        Assert.Contains("larger noise variance", exception.Message);

        // with some noise the curve goes between them: 1/2 * (1 + 2) * 2 / (2 + 0.1)
        Assert.Equal(3 / 2.1, noisy.Fit([0, 0], [1, 2]).Predict(0).Mean, precision: 12);
    }

    [Fact]
    public void Fit_WhenExactObservationsRepeat_FollowsThem()
    {
        var repeated = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0).Fit([0, 1, 1, 2], [0, 0.8, 0.8, 0.9]);
        Assert.Equal(0.8, repeated.Predict(1).Mean, tolerance: 1e-6);
        Assert.InRange(repeated.Predict(1).StandardDeviation, 1e-9, 1e-6);

        // for a line through zero, y at 2 is always twice y at 1
        var line = new GaussianProcess(new LineThroughZero(), noiseVariance: 0);
        Assert.Equal(3, line.Fit([1, 2], [1, 2]).Predict(3).Mean, tolerance: 1e-6);
        Assert.Throws<CalculationException>(() => line.Fit([1, 2], [1, 3]));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)] // the closest to the limit of Cholesky
    [InlineData(5)]
    [InlineData(65)]
    public void Fit_WhenOnlyTheNoiseOfRoundingSeparatesExactObservations_IsNotRefused(int count)
    {
        // over a millionth of a length scale, every covariance rounds to 1. Without the noise of rounding, that
        // matrix is singular
        double[] x = [.. Enumerable.Range(0, count).Select(i => (double)i / count)];
        double[] y = [.. x.Select(_ => 2.0)];

        var posterior = new GaussianProcess(new Rbf(1e6, 4), noiseVariance: 0).Fit(x, y);

        Assert.Equal(2, posterior.Predict(0.5).Mean, tolerance: 1e-9);
    }

    [Fact]
    public void Fit_WhenRepeatedObservationsDiffer_AllowsOnlyWhatRoundingCouldHide()
    {
        // the least noise is 6.2e-15 for two observations, a deviation of 7.9e-8
        var exact = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0);

        Assert.Equal(1, exact.Fit([0, 0], [1, 1 + 2e-7]).Predict(0).Mean, tolerance: 2e-7);
        Assert.Throws<CalculationException>(() => exact.Fit([0, 0], [1, 1 + 2e-6]));
    }

    [Fact]
    public void Fit_WhenOneExactObservationIsWrong_Throws()
    {
        // the least noise is 2.2e-12 for 100 observations, a deviation of 1.5e-6
        double[] x = [.. Enumerable.Range(0, 100).Select(i => i / 16.0)];
        double[] y = [.. x.Select(Math.Sin)];
        y[50] += 2e-5;

        var exact = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0);

        // 99 others that fit do not make up for it
        var exception = Assert.Throws<CalculationException>(() => exact.Fit(x, y));
        Assert.Contains("far from what the model expects", exception.Message);
    }

    [Fact]
    public void Fit_WhenEveryObservationMissesALittle_Throws()
    {
        // readings of y = x, by turns below and above, a million away from the center. The deviation of the least noise
        // is 1.5 there. One miss of 6 could be chance, but not 100 of them
        double[] x = [.. Enumerable.Range(0, 100).Select(i => 1e6 + i)];
        var line = new GaussianProcess(new Linear(1, 1, center: 0), noiseVariance: 0);
        Posterior Fit(double miss) => line.Fit(x, [.. x.Select((t, i) => t + (i % 2 == 0 ? -miss : miss))]);

        Assert.Equal(1e6 + 50.5, Fit(1.5).Predict(1e6 + 50.5).Mean, tolerance: 0.15);
        Assert.Throws<CalculationException>(() => Fit(6));
    }

    [Fact]
    public void Fit_WhenTheKernelIsZeroAtAnExactObservation_AsksForNoiseOrAValidKernel()
    {
        // a random walk (Brownian motion) starts at 0, so its variance there is 0. The kernel is valid
        var walk = new GaussianProcess(new FunctionKernel(Math.Min), noiseVariance: 0);

        var exception = Assert.Throws<CalculationException>(() => walk.Fit([0, 1], [0, 1]));

        Assert.Contains("noise variance is too small", exception.Message);
        Assert.Contains("check that it gives valid covariances", exception.Message);
    }

    [Fact]
    public void Fit_WhenSwappingTwoPointsChangesTheKernel_ThrowsNamingThem()
    {
        // exp(-|a - b|) without the Math.Abs. The half with a > b is valid, so no factorisation can see the mistake
        var gp = new GaussianProcess(new FunctionKernel((a, b) => Math.Exp(-(a - b))), noiseVariance: 0.1);

        var exception = Assert.Throws<CalculationException>(() => gp.Fit([0, 1, 2], [1, 2, 3]));
        Assert.Throws<CalculationException>(() => gp.Fit([0, 1, 2], [1, 2, 3], [0.1, 0.1, 0.1]));

        Assert.Contains("x[1] and x[0] is 0.36", exception.Message);
        Assert.Contains("the other way round it is 2.71", exception.Message);
    }

    [Fact]
    public void Fit_WhenSwappingTwoPointsGivesNaN_Throws()
    {
        // the root of a - b, without the Math.Abs, is NaN if b is larger
        var gp = new GaussianProcess(new FunctionKernel((a, b) => Math.Exp(-Math.Sqrt(a - b))), noiseVariance: 0.1);

        var exception = Assert.Throws<CalculationException>(() => gp.Fit([0, 1, 2], [1, 2, 3]));

        Assert.Contains("the other way round it is NaN", exception.Message);
    }

    [Fact]
    public void Fit_WhenSwappingTwoPointsOnlyChangesTheRounding_Answers()
    {
        // (a * 0.1) * b and (b * 0.1) * a differ in the last digit for a fifth of these pairs
        double[] x = [.. Enumerable.Range(1, 20).Select(i => i / 7.0)];
        var line = new GaussianProcess(new FunctionKernel((a, b) => a * 0.1 * b), noiseVariance: 0.1);

        Assert.True(line.Fit(x, x).Predict(1).Mean > 0.9);
    }

    [Fact]
    public void Fit_WhenRoundingIsAsLargeAsTheObservations_SaysHowToFixTheKernel()
    {
        // in the year 2010 this kernel has a prior variance of 2010^4 = 1.6e13, and a double keeps 16 digits
        double[] year = [.. Enumerable.Range(2000, 24)];
        double[] y = [.. year.Select(t => 0.1 * (t - 2000) + (t % 2 == 0 ? 0.1 : -0.1))];
        Posterior Fit(double center)
        {
            var line = new Linear(1, 1, center);

            return new GaussianProcess(line * line + new Rbf(3, 0.1), noiseVariance: 0.01).Fit(year, y);
        }

        var exception = Assert.Throws<CalculationException>(() => Fit(center: 0));

        Assert.Contains("noise with a variance of 4.2", exception.Message);
        Assert.Contains("the average of x as the center", exception.Message);

        // from python-flint with 300 digits
        Assert.Equal(1.04879738, Fit(center: 2011.5).Predict(2010.5).Mean, tolerance: 1e-6);
        Assert.Equal(0.05518, Fit(center: 2011.5).Predict(2010.5).StandardDeviation, tolerance: 1e-5);
    }

    [Fact]
    public void Fit_WhenEveryObservationEqualsTheMean_ReturnsTheMean()
    {
        // 0.1 * 3 is not exactly 0.3, so the differences are 0 or about 1e-16. There is nothing for rounding to hide
        double[] x = [0, 1, 2, 3, 4, 5];
        double[] y = [.. x.Select(t => 0.1 * 3 * t + 0.1)];

        var line = new GaussianProcess(new Rbf(1, 1), 0, new LinearMean(0.3, 0.1)).Fit(x, y);
        var zero = new GaussianProcess(new Rbf(1, 1), 0).Fit(x, new double[6]);

        Assert.Equal(0.55, line.Predict(1.5).Mean, tolerance: 1e-14);
        Assert.Equal(0, zero.Predict(1.5).Mean);
    }

    [Fact]
    public void Prior_WhenGivenWorkedExample_ReturnsMeanAndKernelInGridOrder()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 4), noiseVariance: 0.1, new LinearMean(2, 3));

        // the points are out of order, and 1 is asked for twice
        var prior = gp.Prior([1, 0, 1]);

        // mean = 2x + 3
        Assert.Equal([5, 3, 5], prior.Mean.AsSpan().ToArray());

        // covariance = 4 * exp(-d^2 / 2), which is 4 for d = 0 and 2.426123 for d = 1. The noise is left out
        Assert.Equal(4, prior.Covariance[0, 0]);
        Assert.Equal(4, prior.Covariance[0, 2]);
        Assert.Equal(2.426123, prior.Covariance[0, 1], precision: 6);
        Assert.Equal(2.426123, prior.Covariance[1, 0], precision: 6);
    }

    [Fact]
    public void Prior_WhenGridIsEmpty_ThrowsArgumentException()
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1);

        Assert.Throws<ArgumentException>("points", () => gp.Prior(Array.Empty<double>()));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Prior_WhenGridValueIsNotFinite_ThrowsNamingItsPosition(double bad)
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1);

        var exception = Assert.Throws<ArgumentException>("points", () => gp.Prior([0, bad]));

        Assert.Contains("points[1]", exception.Message);
    }

    [Fact]
    public void Prior_WhenMeanIsNotFinite_ThrowsNamingItsPosition()
    {
        var gp = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(1e308, 0));

        // 1e308 * 10 overflows to infinity
        var exception = Assert.Throws<CalculationException>(() => gp.Prior([0, 10]));

        Assert.Contains("points[1]", exception.Message);
    }

    [Fact]
    public void Prior_WhenCovarianceIsNotFinite_ThrowsNamingBothPoints()
    {
        var gp = new GaussianProcess(new LineThroughZero(), 0.1);

        // 1e154 * 1e154 still fits in a double, but 1e155 * 1e154 does not
        var exception = Assert.Throws<CalculationException>(() => gp.Prior([1e154, 1e155]));

        Assert.Contains("points[1] and points[0]", exception.Message);
    }

    [Fact]
    public void Prior_WhenOnlyAVarianceIsNotFinite_ThrowsNamingThePoint()
    {
        // the covariance with the point at 0 is 0, but the variance at 1e200 is (1e200)^2
        var gp = new GaussianProcess(new LineThroughZero(), 0.1);

        var exception = Assert.Throws<CalculationException>(() => gp.Prior([0, 1e200]));

        Assert.Contains("points[1] and points[1]", exception.Message);
    }

    [Fact]
    public void Prior_WhenKernelIsNotValid_BlamesTheKernel()
    {
        // each point has a variance of |x - x| = 0, so nothing can vary, but 0 and 1 have a covariance of 1
        var gp = new GaussianProcess(new FunctionKernel((x1, x2) => Math.Abs(x1 - x2)), 0.1);

        var exception = Assert.Throws<CalculationException>(() => gp.Prior([0, 1]));

        Assert.Contains("Check its Covariance method", exception.Message);
        Assert.IsType<CalculationException>(exception.InnerException);
    }

    [Fact]
    public void LogMarginalLikelihood_WhenGivenWorkedExample_ReturnsExpectedScore()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        // Ky = [1.1 a; a 1.1] with a = exp(-1/2), so det(Ky) = 1.21 - a^2 = 0.842121
        // alpha = Ky^-1 * [1, 2] = [-0.134258, 1.892210], so y^T * alpha = 3.650163
        // score = -1/2 * (y^T * alpha + log(det(Ky)) + 2 * log(2 * pi)) = -1/2 * (3.650163 - 0.171832 + 3.675754)
        Assert.Equal(-3.577042552783, gp.Fit([0, 1], [1, 2]).LogMarginalLikelihood, precision: 10);
    }

    [Fact]
    public void LogMarginalLikelihood_WhenComparedWithScikitLearn_ReturnsSameScore()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1.5, variance: 2), noiseVariance: 0.3);

        var posterior = gp.Fit([0, 0.4, 1.1, 3, 3.2], [1, -2, 0.5, 4, 3]);

        Assert.Equal(-16.768998358359, posterior.LogMarginalLikelihood, precision: 10);
    }

    [Fact]
    public void LogMarginalLikelihood_WhenGivenOneObservation_ReturnsLogOfNormalDensity()
    {
        var gp = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.5);

        // one observation of 3 has a normal distribution with mean 0 and variance 1 + 0.5
        var density = Math.Exp(-3 * 3 / (2 * 1.5)) / Math.Sqrt(2 * Math.PI * 1.5);

        Assert.Equal(Math.Log(density), gp.Fit([0], [3]).LogMarginalLikelihood, precision: 12);
    }

    [Fact]
    public void Fit_WhenAMatrixCannotHoldTheCovariances_ThrowsArgumentException()
    {
        // 46,341^2 is just above 2^31, the most entries that an array can have. A Matern kernel needs no matrix
        var x = new double[46_341];
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 10));

        var exception = Assert.Throws<ArgumentException>("x", () => model.Fit(x, x));
        Assert.Contains("46341 observations", exception.Message);
        Assert.Throws<ArgumentException>("x", () => trainer.Train(x, x, model));

        // one fewer fits, but would take 17 GB, so only ask for the check
        model.CheckObservations(new Matrix<double>(46_340, 1), x.AsSpan(1), standardErrors: null);
        new GaussianProcess(new Matern52(1, 1), 0.1)
            .CheckObservations(new Matrix<double>(46_341, 1), x, standardErrors: null);
    }

    [Fact]
    public void PriorAndPredictJoint_WhenAMatrixCannotHoldTheCovariances_ThrowArgumentException()
    {
        var points = new double[46_341];
        var model = new GaussianProcess(new Matern52(1, 1), 0.1);

        Assert.Contains("46341 points", Assert.Throws<ArgumentException>("points", () => model.Prior(points)).Message);
        Assert.Throws<ArgumentException>("points", () => model.Fit([0], [1]).PredictJoint(points));
    }

    [Fact]
    public void LogMarginalLikelihood_WhenLengthScaleIsSensible_ReturnsHigherScore()
    {
        var x = Enumerable.Range(0, 20).Select(i => i * 0.5).ToArray();
        var y = x.Select(Math.Sin).ToArray();

        double Score(double lengthScale) =>
            new GaussianProcess(new Rbf(lengthScale, variance: 1), noiseVariance: 0.01).Fit(x, y).LogMarginalLikelihood;

        Assert.True(Score(1.5) > Score(0.05), "far too wiggly should score worse");
        Assert.True(Score(1.5) > Score(50), "far too stiff should score worse");
    }
}
