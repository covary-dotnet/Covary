using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests;

public class StateSpacePosteriorTests
{
    // out of order, with two observations at the same x, and two that are close together
    private static readonly double[] X = [4.1, 0.3, 2, 2, 9.5, 4.1001, 6];
    private static readonly double[] Y = [0.4, -1.2, 0.9, 1.1, 0.2, 0.5, -0.7];
    private static readonly double[] StandardErrors = [0.1, 0.02, 0.3, 0.1, 0.5, 0.1, 0.2];

    public static TheoryData<Kernel> Materns =>
        [new Matern12(lengthScale: 1.7, variance: 2), new Matern32(1.7, 2), new Matern52(1.7, 2)];

    // two kernels, one kernel twice, and three of which the length scales are a factor of 1e6 apart
    public static TheoryData<Kernel> Sums =>
    [
        new Matern52(1.7, 2) + new Matern12(0.3, 0.5),
        new Matern32(2, 1) + new Matern32(2, 1),
        new Matern12(0.01, 0.2) + (new Matern52(1e4, 1) + new Matern32(1.7, 0.5))
    ];

    [Fact]
    public void Fit_WhenGivenWorkedExample_ReturnsExpectedPosterior()
    {
        // exp(-1 / l) = 0.5, so Ky = [2, 0.5; 0.5, 2], with a determinant of 3.75
        // its inverse is [2, -0.5; -0.5, 2] / 3.75
        // alpha = Ky^-1 * (1, 2) = (1, 3.5) / 3.75 = (4, 14) / 15
        var kernel = new Matern12(lengthScale: 1 / Math.Log(2), variance: 1);

        var posterior = new GaussianProcess(kernel, noiseVariance: 1).Fit([0, 1], [1, 2]);

        Assert.IsType<StateSpacePosterior>(posterior);
        Assert.Equal(4 / 15.0, posterior.Alpha[0], precision: 14);
        Assert.Equal(14 / 15.0, posterior.Alpha[1], precision: 14);

        // y . alpha = 32 / 15
        var score = -(32 / 15.0 + Math.Log(3.75) + 2 * Math.Log(2 * Math.PI)) / 2;
        Assert.Equal(score, posterior.LogMarginalLikelihood, precision: 14);

        // the mean is k . alpha, and the variance 1 - k . (Ky^-1 * k) with k = (1, 0.5) or (0.5, 1): 1 - 2 / 3.75
        var (first, second) = (posterior.Predict(0), posterior.Predict(1));
        Assert.Equal(11 / 15.0, first.Mean, precision: 14);
        Assert.Equal(16 / 15.0, second.Mean, precision: 14);
        Assert.Equal(7 / 15.0, first.Variance, precision: 14);
        Assert.Equal(7 / 15.0, second.Variance, precision: 14);
    }

    [Theory]
    [MemberData(nameof(Materns))]
    [MemberData(nameof(Sums))]
    public void Fit_ForEachKernel_AgreesWithTheCholesky(Kernel kernel)
    {
        var actual = new GaussianProcess(kernel, 0.01, new ConstantMean(3)).Fit(X, Y, StandardErrors);
        var expected = new GaussianProcess(new WithoutState(kernel), 0.01, new ConstantMean(3))
            .Fit(X, Y, StandardErrors);

        Assert.IsType<StateSpacePosterior>(actual);
        Assert.IsType<CholeskyPosterior>(expected);
        AssertClose([expected.LogMarginalLikelihood], [actual.LogMarginalLikelihood]);
        AssertClose(expected.Alpha, actual.Alpha);
        AssertClose(expected.ScoreGradient(), actual.ScoreGradient());
        AssertClose(Numbers(expected.PredictLeaveOneOut()), Numbers(actual.PredictLeaveOneOut()));

        // at an observation, at two that share an x, between them, on both sides, and one of them twice
        double[] points = [4.1, 11, -2, 3, 2, 3];
        AssertClose(Numbers(points.Select(expected.Predict)), Numbers(points.Select(actual.Predict)));

        var (expectedJoint, joint) = (expected.PredictJoint(points), actual.PredictJoint(points));
        AssertClose(expectedJoint.Mean, joint.Mean);
        for (var i = 0; i < points.Length; i++)
        {
            AssertClose(expectedJoint.Covariance.Row(i), joint.Covariance.Row(i));
        }
    }

    public static TheoryData<Kernel, bool> KernelsOfThreeInputs
    {
        get
        {
            var (rough, smooth) = (new Matern12(1, 1), new Matern52(3, 2));

            return new TheoryData<Kernel, bool>
            {
                { smooth.On(1), true },
                { rough.On(1) + smooth.On(1), true },
                { (rough + (smooth + rough)).On(^1..), true },
                { (rough.On(0) + smooth.On(0..1)).On(1..), true },
                { rough.On(0) + smooth.On(1), false }, // two inputs
                { new Matern52([1, 2, 3], 1), false },
                { new Matern52([1, 2], 1).On(1..), false },
                { smooth.On(1) + new Rbf(1, 1).On(1), false }, // no state
                { smooth.On(1) * rough.On(1), false },
                { smooth.On(1) + new WithoutState(rough).On(1), false }
            };
        }
    }

    [Theory]
    [MemberData(nameof(KernelsOfThreeInputs))]
    public void Fit_WhenEveryPartReadsTheSameInput_NeedsNoMatrix(Kernel kernel, bool needsNoMatrix)
    {
        // sorted by one input, the others are out of order
        var x = Matrix<double>.From([[4, 1, 2.5], [1, 3, 2], [2, 2.5, 7], [3, 0, 2]]);
        double[] y = [1, 3, 2, 2.5];

        var actual = new GaussianProcess(kernel, 0.1).Fit(x, y);
        var expected = new GaussianProcess(new WithoutState(kernel), 0.1).Fit(x, y);

        Assert.Equal(needsNoMatrix, actual is StateSpacePosterior);
        AssertClose(expected.Alpha, actual.Alpha);
        AssertClose(expected.ScoreGradient(), actual.ScoreGradient());
        AssertClose(Numbers([expected.Predict([2, 0.5, 6])]), Numbers([actual.Predict([2, 0.5, 6])]));
        AssertClose(expected.PredictJoint(x).Covariance.Row(1), actual.PredictJoint(x).Covariance.Row(1));
    }

    [Fact]
    public void FollowsReadings_WhenTheCurveIgnoresAnInput_LooksAtThatInputToo()
    {
        // a wave along the first input, and the curve runs along the second
        double[] first = [.. Enumerable.Range(0, 100).Select(i => i % 10)];
        double[] second = [.. Enumerable.Range(0, 100).Select(i => i / 10)];
        double[] y = [.. first.Select(at => Math.Sin(at / 2))];
        var kernel = new Matern52(3, 1) + new Matern12(3, 0.1);

        var posterior = new GaussianProcess(kernel.On(1), 0.1).Fit(Matrix<double>.FromColumns(first, second), y);

        Assert.IsType<StateSpacePosterior>(posterior);
        Assert.False(posterior.FollowsReadings);

        // without the first input nobody can see the wave
        Assert.True(new GaussianProcess(kernel, 0.1).Fit(second, y).FollowsReadings);
    }

    [Theory]
    [InlineData(1e-6, 1)]
    [InlineData(1, 1e6)]
    [InlineData(1e6, 1e12)]
    public void Fit_InOtherUnits_ReturnsTheSameCurve(double unit, double start)
    {
        // powers of 10 are not exact in a double, and far from 0 an x has fewer digits, so allow 1e-8
        double[] x = [.. X.Select(at => start + unit * at)];
        double[] y = [.. Y.Select(value => unit * value)];

        var expected = new GaussianProcess(new Matern52(1.7, 2), 0.01).Fit(X, Y).Predict(3);
        var actual = new GaussianProcess(new Matern52(unit * 1.7, unit * unit * 2), unit * unit * 0.01)
            .Fit(x, y).Predict(start + unit * 3);

        Assert.Equal(expected.Mean, actual.Mean / unit, tolerance: 1e-8);
        Assert.Equal(expected.StandardDeviation, actual.StandardDeviation / unit, tolerance: 1e-8);
    }

    [Theory]
    [MemberData(nameof(Materns))]
    [MemberData(nameof(Sums))]
    public void ScoreGradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(Kernel kernel)
    {
        var model = new GaussianProcess(kernel, noiseVariance: 0.1);
        Posterior Fit(Vector<double> settings) => model.WithLogSettings(settings).Fit(X, Y, StandardErrors);

        GradientCheck.MatchesNudges(
            settings => Fit(settings).LogMarginalLikelihood,
            model.LogSettings,
            Fit(model.LogSettings).ScoreGradient());
    }

    [Fact]
    public void ScoreGradient_WhenRoundingMakesTheNoise_MovesItWithTheVariance()
    {
        // then all of Ky is proportional to the variance v, so d score / d log(v) = 1/2 * (y . alpha - n)
        // Ky is 4 * [1, 1; 1, 1] and almost no noise, and y . alpha = 2 * 2 / 4 = 1
        var gradient = new GaussianProcess(new Matern52(lengthScale: 1, variance: 4), noiseVariance: 0)
            .Fit([3, 3], [2, 2]).ScoreGradient();

        Assert.Equal(0, gradient[0], precision: 12);
        Assert.Equal(-0.5, gradient[1], precision: 12);
        Assert.Equal(0, gradient[2]);
    }

    [Fact]
    public void ScoreGradient_WhenRoundingMakesTheNoiseOfASum_SharesItByVariance()
    {
        // the same Ky from two kernels, with 3 and 1 of the variance of 4. So they share the -0.5 above
        var gradient = new GaussianProcess(new Matern52(1, variance: 3) + new Matern12(2, variance: 1), 0)
            .Fit([3, 3], [2, 2]).ScoreGradient();

        AssertClose([0, -0.375, 0, -0.125, 0], gradient);
    }

    [Theory]
    [MemberData(nameof(Materns))]
    public void Predict_AtAnExactObservation_KeepsItsDigits(Kernel kernel)
    {
        var posterior = new GaussianProcess(kernel, noiseVariance: 0).Fit([3], [1]);

        // precisions add: that of the prior, 1 / 2, and that of the observation, whose noise is only rounding
        var expected = 1 / (1 / 2.0 + 1 / posterior.NoiseVariances[0]);
        Assert.Equal(1, posterior.Predict(3).Variance / expected, tolerance: 1e-12);
    }

    [Fact]
    public void Predict_WhenExactObservationsAreCloseTogether_KeepsItsDigits()
    {
        // the variance is 1e-13 of the prior, so 1 minus what the observations explain would keep only a few digits
        // both numbers are from mpmath with 60 digits, and the noise that rounding adds
        var posterior = new GaussianProcess(new Matern52(lengthScale: 100, variance: 1), noiseVariance: 0)
            .Fit([1.693, 1.584], [1, 1.5]);

        var prediction = posterior.Predict(1.573);

        Assert.Equal(1.5504584772570894, prediction.Mean, tolerance: 1e-10); // a 3,000th of the deviation
        Assert.Equal(1, prediction.StandardDeviation / 3.2280993703533828e-7, tolerance: 1e-9);
        Assert.Equal(
            prediction.StandardDeviation,
            Math.Sqrt(posterior.PredictJoint([1.573, 1.7]).Covariance[0, 0]),
            tolerance: 1e-15);
    }

    [Fact]
    public void Predict_WhenOneCurveOfASumIsForgottenFirst_KeepsItsDigits()
    {
        // nothing is left of the shortest curve after a step, and nearly all of the two long ones
        // the numbers are from mpmath with 60 digits
        var kernel = new Matern32(1500, 500) + new Matern52(300, 100) + new Matern12(0.01, 200);
        var posterior = new GaussianProcess(kernel, noiseVariance: 50)
            .Fit([0, 0.5, 1, 2, 3, 3.5, 6, 7.5, 9.5], [5, 12, 10, 4, -5, 5, 8, -2, 4]);

        var prediction = posterior.Predict(1.5);
        Assert.Equal(4.3551666668397437, prediction.Mean, tolerance: 1e-12);
        Assert.Equal(15.051942853231375, prediction.StandardDeviation, tolerance: 1e-12);

        var first = posterior.PredictLeaveOneOut()[0];
        Assert.Equal(4.2792464195425377, first.Mean, tolerance: 1e-12);
        Assert.Equal(16.725568836468925, first.StandardDeviation, tolerance: 1e-12);
    }

    [Theory]
    [MemberData(nameof(Materns))]
    public void Fit_WhenAGapIsManyLengthScalesLong_StartsAgainFromThePrior(Kernel kernel)
    {
        var model = new GaussianProcess(kernel, noiseVariance: 0.01);

        var together = model.Fit([0, 1, 1e5], [1, 0.5, 2]);

        // nothing is left of the curve in the gap, so the two sides are independent and their scores add up
        var apart = model.Fit([0, 1], [1, 0.5]).LogMarginalLikelihood + model.Fit([1e5], [2]).LogMarginalLikelihood;
        Assert.Equal(apart, together.LogMarginalLikelihood, precision: 12);

        var middle = together.Predict(5e4);
        Assert.Equal(0, middle.Mean, precision: 14);
        Assert.Equal(2, middle.Variance, precision: 14);
    }

    [Fact]
    public void Fit_WhenThereAreManyObservations_NeedsNoMatrix()
    {
        // no array can hold the 50,000^2 covariances
        double[] x = [.. Enumerable.Range(0, 50_000).Select(i => i / 500.0)];
        double[] y = [.. x.Select((t, i) => Math.Sin(t) + (i % 2 == 0 ? 0.1 : -0.1))];

        var posterior = new GaussianProcess(new Matern52(lengthScale: 2, variance: 1), noiseVariance: 0.01).Fit(x, y);

        // some hundred observations are close enough to count, so the deviation is near 0.1 / root(500) = 0.004
        var prediction = posterior.Predict(50.001);
        Assert.Equal(Math.Sin(50.001), prediction.Mean, tolerance: 0.01);
        Assert.InRange(prediction.StandardDeviation, 0.002, 0.01);

        // what follows needs the diagonal of the inverse, or the nearest observations
        Assert.InRange(posterior.PredictLeaveOneOut()[25_000].StandardDeviation, 0.1, 0.101);
        Assert.True(double.IsFinite(posterior.ScoreGradient().Norm));
        Assert.True(posterior.FollowsReadings);
    }

    [Theory]
    [InlineData(false, 55)]
    [InlineData(true, 52)]
    public void Fit_ForRandomPrograms_RefusesWhatTheCholeskyRefuses(bool isTwice, int expected)
    {
        // few digits in x repeat it, and different y there without noise cannot be fitted
        var random = new Random(9);
        var (refused, refusedByTheCholesky, different) = (0, 0, 0);
        for (var run = 0; run < 300; run++)
        {
            double[] x = [.. Enumerable.Range(0, 12).Select(_ => Math.Round(10 * random.NextDouble(), 1 + run % 3))];
            double[] y = [.. x.Select(at => Math.Sin(at) + 0.01 * random.NextDouble())];
            var noise = run % 2 == 0 ? 0 : 1e-4;
            Kernel kernel = new Matern52(lengthScale: Math.Exp(4 * random.NextDouble()), variance: 1);
            if (isTwice) kernel += kernel; // nothing can tell the two curves of the sum apart

            var isRefused = IsRefused(new GaussianProcess(kernel, noise), x, y);
            var isRefusedByTheCholesky = IsRefused(new GaussianProcess(new WithoutState(kernel), noise), x, y);
            if (isRefused) refused++;
            if (isRefusedByTheCholesky) refusedByTheCholesky++;
            if (isRefused != isRefusedByTheCholesky) different++;

            // what Fit accepts can predict, or this throws
            if (!isRefused) new GaussianProcess(kernel, noise).Fit(x, y).PredictJoint([x[0], x[1], 3.3]);
        }

        Assert.Equal(0, different);
        Assert.Equal(expected, refused);
        Assert.Equal(expected, refusedByTheCholesky);
    }

    [Fact]
    public void Fit_WhenAStandardErrorIsTooLargeToSquare_NamesTheObservation()
    {
        var model = new GaussianProcess(new Matern52(1, 1), noiseVariance: 0.1);

        var exception = Assert.Throws<CalculationException>(() => model.Fit([0, 1, 2], [1, 2, 3], [0.1, 1e200, 0.1]));

        Assert.Contains("x[1] and x[1]", exception.Message);

        // the square of this one is 1e308, which a double can hold
        var last = model.Fit([0, 1, 2], [1, 2, 3], [0.1, 1e154, 0.1]);
        var expected = new GaussianProcess(new WithoutState(new Matern52(1, 1)), 0.1)
            .Fit([0, 1, 2], [1, 2, 3], [0.1, 1e154, 0.1]);
        Assert.Equal(expected.LogMarginalLikelihood, last.LogMarginalLikelihood, precision: 9);
        Assert.Equal(expected.Predict(1).Mean, last.Predict(1).Mean, precision: 12);
    }

    [Fact]
    public void Fit_WhenTheUnitsAreTooSmallForTheNoise_Throws()
    {
        // rounding makes noise of about 1e-314 here, and 1 / 1e-314 is infinite
        Assert.Throws<CalculationException>(
            () => new GaussianProcess(new Matern52(1, 1e-300), 0).Fit([0, 1, 2], [1e-150, 2e-150, 1e-150]));

        var small = new GaussianProcess(new Matern52(1, 1e-200), 0).Fit([0, 1, 2], [1e-100, 2e-100, 1e-100]);
        Assert.Equal(2, small.Predict(1).Mean / 1e-100, precision: 9);
    }

    [Theory]
    [MemberData(nameof(Materns))]
    public void Train_ForEachMatern_EndsWhereTheCholeskyDoes(Kernel kernel)
    {
        double[] x = [.. Enumerable.Range(0, 30).Select(i => i / 3.0)];
        double[] y = [.. x.Select((at, i) => Math.Sin(at) + (i % 3 - 1) * 0.2)];
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-6, 100));

        var actual = trainer.Train(x, y, new GaussianProcess(kernel, 0.1));
        var expected = trainer.Train(x, y, new GaussianProcess(new WithoutState(kernel), 0.1));

        Assert.True(actual.Converged);
        Assert.Equal(expected.Posterior.LogMarginalLikelihood, actual.Posterior.LogMarginalLikelihood, precision: 9);
        Assert.Equal(expected.Model.LogSettings.ToArray(), actual.Model.LogSettings.ToArray(), Within(1e-6));
    }

    [Theory]
    [MemberData(nameof(Materns))]
    [MemberData(nameof(Sums))]
    public void Step_ForEachKernel_GivesTheCovarianceOfTheKernel(Kernel kernel)
    {
        var curve = kernel.StateSpace(inputs: 1)!.Value.Curve;

        foreach (var dx in new[] { 0, 1e-3, 0.4, 3, 40, 1e200 })
        {
            // the next state is F * state + noise, so Cov(next, state) = F * Prior, and its first number is k(dx)
            var (f, q) = curve.Step(dx);
            Assert.Equal(kernel.Covariance(0, dx), (f * curve.Prior)[0, 0], precision: 14);

            // what is lost of the state comes back as noise, so the next state varies as much as this one
            var next = f * curve.Prior * f.Transpose() + q;
            for (var i = 0; i < curve.Size; i++) Assert.Equal(curve.Prior[i, i], next[i, i], precision: 14);
        }

        // so far away nothing changes with a length scale, and it is not infinity * 0
        var gradient = new double[kernel.SettingCount];
        var ones = StateMatrix.Identity(curve.Size);
        curve.AddGradient(1e200, curve.Prior, ones, ones, gradient);
        Assert.Equal(0, gradient[0], tolerance: 1e-290);
    }

    [Fact]
    public void Step_ForASum_StartsTheStateWithTheSum()
    {
        // 0.5 is left of f, and 0.8 of g. With h = f + g, h goes to 0.5 * f + 0.8 * g = 0.5 * h + 0.3 * g
        // their noises are 1 - 0.5^2 = 0.75 and 1 - 0.8^2 = 0.36. h gets both, and shares that of g with g
        var sum = new Matern12(-1 / Math.Log(0.5), 1) + new Matern12(-1 / Math.Log(0.8), 1);

        var (f, q) = sum.StateSpace(inputs: 1)!.Value.Curve.Step(1);

        AssertClose([0.5, 0.3, 0, 0.8], [f[0, 0], f[0, 1], f[1, 0], f[1, 1]]);
        AssertClose([1.11, 0.36, 0.36, 0.36], [q[0, 0], q[0, 1], q[1, 0], q[1, 1]]);
    }

    private static bool IsRefused(GaussianProcess model, double[] x, double[] y)
    {
        try
        {
            model.Fit(x, y);
            return false;
        }
        catch (CalculationException)
        {
            return true;
        }
    }

    private static double[] Numbers(IEnumerable<Prediction> predictions) =>
        [.. predictions.SelectMany(prediction => new[] { prediction.Mean, prediction.Variance })];

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual) =>
        Assert.Equal(expected.ToArray(), actual.ToArray(), Within(1e-10));

    private static Func<double, double, bool> Within(double tolerance) => (a, b) => Math.Abs(a - b) <= tolerance;
}
