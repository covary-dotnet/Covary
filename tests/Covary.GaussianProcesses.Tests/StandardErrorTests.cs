using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses.Tests;

/// <summary>Observations that are not equally sure, each with a standard error of its own.</summary>
public class StandardErrorTests
{
    private static readonly double[] X = [0, 0.4, 1.1, 3, 3.2];
    private static readonly double[] Y = [1, -2, 0.5, 4, 3];
    private static readonly double[] Errors = [0.1, 1, 0.3, 0.5, 0.2];

    private static readonly GaussianProcessTrainer Trainer = new(new Bfgs<double>(tolerance: 1e-5, maxIterations: 200));

    private static GaussianProcess Model(double noiseVariance = 0.3) => new(new Rbf(1.5, 2), noiseVariance);

    [Fact]
    public void Fit_WhenTwoReadingsShareAPlace_WeighsThemByTheirPrecisions()
    {
        // 1 +- 1, 5 +- root(3), and the prior 0 +- root(3) have the precisions 1, 1/3 and 1/3, together 5/3
        // so the variance is 3/5, and the mean is (1 * 1 + 5 * 1/3) * 3/5 = 1.6
        var posterior = new GaussianProcess(new Rbf(1, 3), noiseVariance: 0).Fit([0, 0], [1, 5], [1, Math.Sqrt(3)]);

        var prediction = posterior.Predict(0);

        Assert.Equal(1.6, prediction.Mean, tolerance: 1e-13);
        Assert.Equal(0.6, prediction.Variance, tolerance: 1e-13);
    }

    [Fact]
    public void Fit_WithStandardErrors_AgreesWithReferenceValues()
    {
        // from Python's mpmath with 50 digits, and scikit-learn 1.9.0 gives the same with alpha = errors^2
        var posterior = Model().Fit(X, Y, Errors);

        var prediction = posterior.Predict(2);
        var gradient = posterior.ScoreGradient();

        Assert.Equal(-11.950827799384227, posterior.LogMarginalLikelihood, tolerance: 1e-13);
        Assert.Equal(1.8273881383413783, prediction.Mean, tolerance: 1e-14);
        Assert.Equal(0.35325623043209461, prediction.Variance, tolerance: 1e-14);
        Assert.Equal(-1.53347777435888, gradient[0], tolerance: 1e-13);
        Assert.Equal(1.424699832111198, gradient[1], tolerance: 1e-13);
        Assert.Equal(0.85901425022157566, gradient[2], tolerance: 1e-13);
    }

    [Fact]
    public void Fit_WhenReadingsAreAveraged_GivesTheSameCurve()
    {
        // the average of n readings with the noise v has the standard error root(v / n), and says as much as they do
        const double noise = 0.2;
        var random = new Random(3);
        for (var set = 0; set < 50; set++)
        {
            double[][] readings =
                [.. Enumerable.Range(0, 12).Select(i => Enumerable.Range(0, random.Next(1, 9))
                    .Select(_ => Math.Sin(i) + random.NextDouble() - 0.5).ToArray())];
            double[] eachX = [.. readings.SelectMany((group, i) => group.Select(_ => (double)i))];
            double[] x = [.. Enumerable.Range(0, 12)];
            double[] errors = [.. readings.Select(group => Math.Sqrt(noise / group.Length))];

            var each = Model(noise).Fit(eachX, [.. readings.SelectMany(group => group)]).Predict(4.3);
            var averages = Model(0).Fit(x, [.. readings.Select(group => group.Average())], errors).Predict(4.3);

            Assert.Equal(each.Mean, averages.Mean, tolerance: 1e-12);
            Assert.Equal(each.Variance, averages.Variance, tolerance: 1e-12);
        }
    }

    [Fact]
    public void Fit_WhenAllErrorsAreEqual_MatchesThatMuchMoreNoise()
    {
        var expected = Model(0.25 + 0.3).Fit(X, Y);

        var posterior = Model(0.3).Fit(X, Y, [0.5, 0.5, 0.5, 0.5, 0.5]);

        Assert.Equal(expected.Predict(2), posterior.Predict(2));
        Assert.Equal(expected.LogMarginalLikelihood, posterior.LogMarginalLikelihood);
    }

    [Fact]
    public void Fit_WhenAnErrorIsHuge_IgnoresThatReading()
    {
        double[] errors = [0.1, 1, 1e100, 0.5, 0.2];

        var prediction = Model().Fit(X, Y, errors).Predict(2);

        var without = Model().Fit([0, 0.4, 3, 3.2], [1, -2, 4, 3], [0.1, 1, 0.5, 0.2]).Predict(2);
        Assert.Equal(without.Mean, prediction.Mean, tolerance: 1e-13);
        Assert.Equal(without.Variance, prediction.Variance, tolerance: 1e-13);
    }

    [Fact]
    public void Fit_WhenAnErrorIsTiny_FollowsThatReading()
    {
        // the square of 1e-200 is 0, so rounding makes the noise there
        var prediction = Model(0).Fit(X, Y, [1, 1, 1e-200, 1, 1]).Predict(1.1);

        Assert.Equal(0.5, prediction.Mean, tolerance: 1e-6);
        Assert.InRange(prediction.StandardDeviation, 1e-9, 1e-6);
    }

    [Fact]
    public void Fit_WhenRoundingIsBelowTheErrors_Answers()
    {
        // rounding makes noise with a variance of about 0.5 here, more than the model has and less than the errors
        var model = new GaussianProcess(new Rbf(1.5, 2e13), noiseVariance: 0);

        var prediction = model.Fit(X, Y, [1, 1, 1, 1, 1]).Predict(1.1);

        Assert.InRange(prediction.StandardDeviation, 0.5, 1);
    }

    [Fact]
    public void Fit_WhenYIsInOtherUnits_ScalesTheCurve()
    {
        const double unit = 1 << 20;
        var expected = Model().Fit(X, Y, Errors).Predict(2);
        var model = new GaussianProcess(new Rbf(1.5, 2 * unit * unit), 0.3 * unit * unit);

        var prediction = model.Fit(X, [.. Y.Select(v => v * unit)], [.. Errors.Select(e => e * unit)]).Predict(2);

        Assert.Equal(expected.Mean, prediction.Mean / unit, tolerance: 1e-13);
        Assert.Equal(expected.Variance, prediction.Variance / (unit * unit), tolerance: 1e-13);
    }

    [Fact]
    public void Fit_WhenReadingsComeInAnotherOrder_GivesTheSameCurve()
    {
        var expected = Model().Fit(X, Y, Errors).Predict(2);

        var prediction = Model().Fit([.. X.Reverse()], [.. Y.Reverse()], [.. Errors.Reverse()]).Predict(2);

        Assert.Equal(expected.Mean, prediction.Mean, tolerance: 1e-13);
        Assert.Equal(expected.Variance, prediction.Variance, tolerance: 1e-13);
    }

    [Fact]
    public void Fit_WhenTheErrorsChangeAfterwards_IsNotAffected()
    {
        double[] errors = [.. Errors];
        var posterior = Model().Fit(X, Y, errors);
        var gradient = posterior.ScoreGradient();

        errors.AsSpan().Fill(100);

        Assert.Equal(gradient.ToArray(), posterior.ScoreGradient().ToArray());
    }

    [Fact]
    public void Fit_WithSeveralInputs_TakesErrorsToo()
    {
        var x = Matrix<double>.FromColumns(X, [2, 2, 2, 2, 2]);

        var prediction = new GaussianProcess(new Rbf([1.5, 1], 2), 0.3).Fit(x, Y, Errors).Predict([2, 2]);

        Assert.Equal(Model().Fit(X, Y, Errors).Predict(2), prediction);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void FitTrainAndPredictObservation_WhenAnErrorIsNotAboveZero_ThrowNamingIt(double bad)
    {
        double[] errors = [0.1, bad, 0.3, 0.5, 0.2];
        var posterior = Model().Fit(X, Y, Errors);

        var fit = Assert.Throws<ArgumentException>("standardErrors", () => Model().Fit(X, Y, errors));
        var train = Assert.Throws<ArgumentException>("standardErrors", () => Trainer.Train(X, Y, errors, Model()));
        var predict = Assert.Throws<ArgumentException>(
            "standardError", () => posterior.PredictObservation(2, standardError: bad));

        Assert.StartsWith($"standardErrors[1] is {bad}, but must be finite and above 0", fit.Message);
        Assert.Equal(fit.Message, train.Message);
        Assert.StartsWith($"standardError is {bad}, but must be finite and above 0", predict.Message);
    }

    [Fact]
    public void FitAndTrain_WhenThereAreTooFewErrors_Throw()
    {
        var fit = Assert.Throws<ArgumentException>("standardErrors", () => Model().Fit(X, Y, []));
        Assert.Throws<ArgumentException>("standardErrors", () => Trainer.Train(X, Y, [0.1, 0.2], Model()));

        Assert.StartsWith("y has 5 values, but standardErrors has 0", fit.Message);
    }

    [Fact]
    public void PredictObservation_WhenGivenAnError_AddsItsVarianceAndTheNoise()
    {
        var posterior = Model(0.3).Fit(X, Y, Errors);
        var curve = posterior.Predict(2);

        var observation = posterior.PredictObservation(2, standardError: 0.5);

        Assert.Equal(curve.Mean, observation.Mean);
        Assert.Equal(curve.Variance + 0.3 + 0.25, observation.Variance, tolerance: 1e-15);
    }

    [Fact]
    public void PredictObservation_WhenTheErrorOfTheNewOneIsNotKnown_Throws()
    {
        // also if all errors are equal, or a program would work until one of them changes
        var different = Model().Fit(X, Y, Errors);
        var equal = Model().Fit(X, Y, [0.1, 0.1, 0.1, 0.1, 0.1]);

        Assert.Throws<InvalidOperationException>(() => different.PredictObservation(2));
        Assert.Throws<InvalidOperationException>(() => equal.PredictObservation([2]));
    }

    [Fact]
    public void PredictObservation_WhenTheObservationsHadNoErrors_StillTakesOne()
    {
        var posterior = Model(0.3).Fit(X, Y);

        var observation = posterior.PredictObservation(2, standardError: 0.5);

        Assert.Equal(posterior.PredictObservation(2).Variance + 0.25, observation.Variance, tolerance: 1e-15);
    }

    [Fact]
    public void PredictLeaveOneOut_WithStandardErrors_MatchesFittingAgainWithoutEachOne()
    {
        var predictions = Model().Fit(X, Y, Errors).PredictLeaveOneOut();

        for (var i = 0; i < X.Length; i++)
        {
            var others = Enumerable.Range(0, X.Length).Where(j => j != i).ToArray();
            var expected = Model()
                .Fit([.. others.Select(j => X[j])], [.. others.Select(j => Y[j])], [.. others.Select(j => Errors[j])])
                .PredictObservation(X[i], standardError: Errors[i]);

            Assert.Equal(expected.Mean, predictions[i].Mean, tolerance: 1e-12);
            Assert.Equal(expected.Variance, predictions[i].Variance, tolerance: 1e-12);
        }
    }

    [Fact]
    public void ScoreGradient_WhenSomeErrorsAreBelowRounding_AgreesWithReferenceValues()
    {
        // rounding makes noise with a variance of 6e-10. The errors of 5e-5 give 2.5e-9, so they still decide there
        // from Python's mpmath with 50 digits. Rounding leaves about 4 digits after the point here
        double[] x = [0, 0.4, 1.1, 3, 3, 3.2];
        double[] y = [0.1, 0.3, 0.2, 0.4, 0.4, 0.5];
        double[] errors = [1e-9, 0.5, 1e-9, 5e-5, 5e-5, 1e-9];

        var gradient = new GaussianProcess(new Rbf(1.5, 2e4), noiseVariance: 1e-14).Fit(x, y, errors).ScoreGradient();

        Assert.Equal(6.72694333, gradient[0], tolerance: 1e-3);
        Assert.Equal(-2.49791769, gradient[1], tolerance: 1e-3);
        Assert.Equal(-1.999992e-6, gradient[2], tolerance: 1e-8);
    }

    [Fact]
    public void Train_WhenErrorsAreRight_FindsLittleOnTopAndABetterCurve()
    {
        var (x, y, errors) = Readings(seed: 1, scatter: 0);

        var with = Trainer.Train(x, y, errors, Starts(x, y));
        var without = Trainer.Train(x, y, Starts(x, y));

        Assert.True(with.Converged);
        Assert.InRange(with.Model.NoiseVariance, 0, 0.001);
        Assert.InRange(ErrorOf(with.Posterior), 0, 0.5 * ErrorOf(without.Posterior));
    }

    [Fact]
    public void Train_WhenErrorsLeaveSomethingOut_FindsItOnTop()
    {
        var (x, y, errors) = Readings(seed: 2, scatter: 0.2);

        var result = Trainer.Train(x, y, errors, Starts(x, y));

        // from the 20 good readings, a deviation of 0.2 is only known to about 0.04
        Assert.InRange(Math.Sqrt(result.Model.NoiseVariance), 0.1, 0.3);
    }

    [Fact]
    public void FitAndTrain_WhenTheModelWasTrainedWithErrorsButGetsNone_Throw()
    {
        // its noise is only what came on top of the errors, so an answer would believe every reading
        var trained = Trainer.Train(X, Y, Errors, Model()).Model;
        var rebuilt = trained.WithLogSettings(trained.LogSettings);
        var trainedAgain = Trainer.Train(X, Y, Errors, trained).Model;

        foreach (var model in new[] { trained, rebuilt, trainedAgain })
        {
            Assert.True(model.RequiresStandardErrors);
            Assert.Throws<InvalidOperationException>(() => model.Fit(X, Y));
            Assert.Throws<InvalidOperationException>(() => model.Fit(Matrix<double>.FromColumns(X), Y));
            Assert.Throws<InvalidOperationException>(() => Trainer.Train(X, Y, model));
            Assert.Throws<InvalidOperationException>(() => Trainer.Train(X, Y, Model(), model));
            model.Fit(X, Y, Errors);
        }
    }

    [Fact]
    public void Fit_WhenTheModelWasNotTrainedWithErrors_NeedsNone()
    {
        var start = Model();
        var trained = Trainer.Train(X, Y, Errors, start).Model;

        // neither training nor Fit changes the model it was given
        Assert.False(start.RequiresStandardErrors);
        start.Fit(X, Y, Errors);
        start.Fit(X, Y);
        var without = Trainer.Train(X, Y, start).Model;
        Assert.False(without.RequiresStandardErrors);
        without.Fit(X, Y);

        // to use the trained kernel without errors, write the noise yourself
        new GaussianProcess(trained.Kernel, noiseVariance: 0.1, trained.Mean).Fit(X, Y);
    }

    /// <summary>40 readings of sin(x), half with an error of 0.05 and half of 0.5, plus scatter on top.</summary>
    private static (double[] X, double[] Y, double[] Errors) Readings(int seed, double scatter)
    {
        var random = new Random(seed);
        double[] x = [.. Enumerable.Range(0, 40).Select(i => i / 4.0)];
        double[] errors = [.. x.Select((_, i) => i % 2 == 0 ? 0.05 : 0.5)];
        double[] y = [.. x.Select((at, i) =>
            Normal.FromVariance(Math.Sin(at), errors[i] * errors[i] + scatter * scatter).Sample(random))];

        return (x, y, errors);
    }

    private static GaussianProcess[] Starts(double[] x, double[] y)
    {
        var range = x.Max() - x.Min();
        var variance = y.SampleVariance();
        var mean = new ConstantMean(y.Mean());

        return [.. new[] { range / 50, range / 10, range / 2 }
            .Select(lengthScale => new GaussianProcess(new Rbf(lengthScale, variance), variance / 10, mean))];
    }

    /// <summary>The root mean square distance to sin(x).</summary>
    private static double ErrorOf(Posterior posterior) => Math.Sqrt(
        Enumerable.Range(0, 100).Average(i => Math.Pow(posterior.Predict(i / 10.0).Mean - Math.Sin(i / 10.0), 2)));
}
