using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;
using Covary.Numerics;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses.Tests;

public class GaussianProcessTrainerTests
{
    [Fact]
    public void Train_WhenMeanIsFixed_OptimizesResidualsAndKeepsMeanForPrediction()
    {
        var mean = new LinearMean(2, 3);
        var model = new GaussianProcess(new Rbf(1, 1), 0.1, mean);
        var trainer = new GaussianProcessTrainer(new FixedOptimizer());
        var expected = new GaussianProcess(new Rbf(0.5, 2), 0.25).Fit([0, 1], [1, 0]);

        var result = trainer.Train([0, 1], [4, 5], model);

        Assert.Equal(-expected.LogMarginalLikelihood, result.Optimization.Value, precision: 12);
        Assert.Same(mean, result.Model.Mean);
        Assert.Equal(expected.LogMarginalLikelihood, result.Posterior.LogMarginalLikelihood, precision: 12);
        Assert.Equal(4 + expected.Predict(0.5).Mean, result.Posterior.Predict(0.5).Mean, precision: 12);
    }

    [Fact]
    public void Train_WhenGivenModel_StartsAtItsLogSettings()
    {
        var model = new GaussianProcess(new Rbf(1.5, 2), 0.3);
        var optimizer = new FixedOptimizer();

        new GaussianProcessTrainer(optimizer).Train([0, 1], [1, 2], model);

        Assert.Equal(model.LogSettings.AsSpan().ToArray(), optimizer.Initial.AsSpan().ToArray());
    }

    [Fact]
    public void Train_WhenOptimizerChangesSettings_ReturnsNewModelAndLeavesOriginalUnchanged()
    {
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);
        var trainer = new GaussianProcessTrainer(new FixedOptimizer());

        var result = trainer.Train([0, 1], [1, 2], model);

        Assert.Equal(2, result.Model.Kernel.Covariance(0, 0), precision: 12);
        Assert.Equal(2 * Math.Exp(-0.5), result.Model.Kernel.Covariance(0, 0.5), precision: 12);
        Assert.Equal(0.25, result.Model.NoiseVariance, precision: 12);
        Assert.Equal([0, 0, Math.Log(0.1)], model.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void Train_WhenOptimizerStops_ReturnsPosteriorForFinalSettings()
    {
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);
        var trainer = new GaussianProcessTrainer(new FixedOptimizer());
        var expected = new GaussianProcess(new Rbf(0.5, 2), 0.25).Fit([0, 1], [1, 2]);

        var result = trainer.Train([0, 1], [1, 2], model);

        Assert.Equal(expected.LogMarginalLikelihood, result.Posterior.LogMarginalLikelihood, precision: 12);
        Assert.Equal(expected.Predict(0.3).Mean, result.Posterior.Predict(0.3).Mean, precision: 12);
        Assert.Equal(expected.Predict(0.3).Variance, result.Posterior.Predict(0.3).Variance, precision: 12);
        Assert.Equal(-expected.LogMarginalLikelihood, result.Optimization.Value, precision: 12);
    }

    [Fact]
    public void Train_WhenIterationLimitIsReached_PreservesOptimizerResult()
    {
        var optimizer = new FixedOptimizer();
        var trainer = new GaussianProcessTrainer(optimizer);

        var result = trainer.Train([0], [1], new GaussianProcess(new Rbf(1, 1), 0.1));

        Assert.Equal(TerminationReason.MaximumIterations, result.Optimization.Reason);
        Assert.Equal(7, result.Optimization.Iterations);
        Assert.Equal(optimizer.Final.AsSpan().ToArray(), result.Optimization.Position.AsSpan().ToArray());
    }

    [Fact]
    public void Train_WhenOptimizerReportsNumericalFailure_ThrowsCalculationException()
    {
        var trainer = new GaussianProcessTrainer(new FixedOptimizer(TerminationReason.NumericalFailure));
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);

        Assert.Throws<CalculationException>(() => trainer.Train([0], [1], model));
    }

    [Theory]
    [InlineData(1e3)]
    [InlineData(1e6)]
    public void Train_WhenLearningRateIsTooLarge_ThrowsCalculationException(double learningRate)
    {
        var trainer = new GaussianProcessTrainer(new GradientDescent<double>(learningRate, 1e-8, 100));
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);

        var exception = Assert.Throws<CalculationException>(() => trainer.Train([0, 1], [1, 2], model));

        Assert.Contains("smaller learning rate", exception.Message);
    }

    [Fact]
    public void Train_WhenXAndYLengthsDiffer_ThrowsArgumentException()
    {
        var trainer = new GaussianProcessTrainer(OneSmallStep);
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);

        Assert.Throws<ArgumentException>(() => trainer.Train([0, 1], [1], model));
    }

    [Fact]
    public void Train_WhenObservationIsNaN_ThrowsNamingItsPosition()
    {
        var trainer = new GaussianProcessTrainer(OneSmallStep);
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);

        var exception = Assert.Throws<ArgumentException>("y", () => trainer.Train([0, 1], [1, double.NaN], model));

        Assert.Contains("y[1]", exception.Message);
    }

    [Fact]
    public void Train_WhenALaterStartHasNoNoise_ThrowsNamingItBeforeTraining()
    {
        var optimizer = new FixedOptimizer();
        var trainer = new GaussianProcessTrainer(optimizer);
        var noisy = new GaussianProcess(new Rbf(1, 1), 0.1);
        var exact = new GaussianProcess(new Rbf(1, 1), 0);

        var exception = Assert.Throws<ArgumentException>("starts", () => trainer.Train([0], [1], [noisy, exact]));

        Assert.Contains("starts[1] has a noise variance of 0", exception.Message);
        Assert.Contains("start from a tenth of the variance of y", exception.Message);
        Assert.Equal(0, optimizer.Initial.Length); // it was never called
    }

    [Fact]
    public void Train_WhenTheMeanOfALaterStartIsInfinite_ThrowsBeforeTraining()
    {
        // a mistake in one model must not be passed over because another one works
        var optimizer = new FixedOptimizer();
        var trainer = new GaussianProcessTrainer(optimizer);
        var good = new GaussianProcess(new Rbf(1, 1), 0.1);
        var broken = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(slope: 1e308, intercept: 0));

        var exception = Assert.Throws<CalculationException>(() => trainer.Train([10], [1], [good, broken]));

        Assert.StartsWith("y[0] minus the mean at x[0]", exception.Message);
        Assert.Equal(0, optimizer.Initial.Length);
    }

    [Fact]
    public void Train_WhenTheKernelOfALaterStartIsNotSymmetric_ThrowsBeforeTraining()
    {
        var optimizer = new FixedOptimizer();
        var trainer = new GaussianProcessTrainer(optimizer);
        var good = new GaussianProcess(new Rbf(1, 1), 0.1);
        var broken = new GaussianProcess(new FunctionKernel((a, b) => Math.Exp(-(a - b))), 0.1);

        var exception = Assert.Throws<CalculationException>(() => trainer.Train([0, 1], [1, 2], [good, broken]));

        Assert.StartsWith("The covariance of x[1] and x[0]", exception.Message);
        Assert.Equal(0, optimizer.Initial.Length);
    }

    public static TheoryData<Kernel> Kernels =>
    [
        new Rbf(1, 1),
        new Matern32(1, 1),
        new Matern52(1, 1),
        new Periodic(lengthScale: 1, period: 3, variance: 1),
        new RationalQuadratic(lengthScale: 1, alpha: 3, variance: 1)
    ];

    [Theory]
    [MemberData(nameof(Kernels))]
    public void Train_WhenGivenOneSmallStep_KeepsKernelTypeAndImprovesLogMarginalLikelihood(Kernel kernel)
    {
        var model = new GaussianProcess(kernel, 0.1);
        var trainer = new GaussianProcessTrainer(OneSmallStep);
        var before = model.Fit([0, 1], [1, 2]);

        var result = trainer.Train([0, 1], [1, 2], model);

        Assert.IsType(kernel.GetType(), result.Model.Kernel);
        Assert.True(result.Posterior.LogMarginalLikelihood > before.LogMarginalLikelihood);
    }

    [Fact]
    public void Train_WhenGivenNoisySine_BfgsMatchesAdamWithFewerEvaluations()
    {
        // compare evaluations and not iterations, because one BFGS iteration can evaluate several trial steps
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);
        var (x, y) = NoisySine();
        var bfgs = new CountingOptimizer(new Bfgs<double>(1e-5, 100));
        var adam = new CountingOptimizer(new Adam<double>(0.05, 1e-5, 2000));

        var fromBfgs = new GaussianProcessTrainer(bfgs).Train(x, y, model);
        var fromAdam = new GaussianProcessTrainer(adam).Train(x, y, model);

        Assert.True(fromBfgs.Converged);
        Assert.True(fromAdam.Converged);
        Assert.Equal(fromAdam.Posterior.LogMarginalLikelihood, fromBfgs.Posterior.LogMarginalLikelihood, precision: 8);
        Assert.True(
            bfgs.Evaluations * 5 < adam.Evaluations,
            $"BFGS took {bfgs.Evaluations}, Adam took {adam.Evaluations}");
    }

    [Fact]
    public void Train_WhenOneStartTreatsObservationsAsUnrelated_SeveralStartsFindTheWaves()
    {
        var (x, y) = FiveScaledWaves();
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 200));
        double[] lengthScales = [0.03, 0.1, 0.3, 1];
        GaussianProcess[] starts = [.. lengthScales.Select(l => new GaussianProcess(new Rbf(l, 1), 0.1))];

        var fromOne = trainer.Train(x, y, starts[^1]);
        var fromSeveral = trainer.Train(x, y, starts);

        var unrelated = ScoreIfUnrelated(y);
        Assert.True(fromOne.Converged);
        Assert.Equal(unrelated, fromOne.Posterior.LogMarginalLikelihood, tolerance: 0.01);

        // a wave has a variance of 1/2 and the noise 0.05^2 / 3, so about 0.0017 of the scaled variance is noise
        Assert.True(fromSeveral.Posterior.LogMarginalLikelihood > unrelated + 100);
        Assert.InRange(fromSeveral.Model.NoiseVariance, 0.0017 / 2, 0.0017 * 2);
    }

    [Theory]
    [InlineData(new[] { 0, -0.5, 0.25, 0, 0.75 }, new[] { 0, 0, 7 / 3.0, -5 / 3.0, 0 }, 0.01)]
    [InlineData(new double[] { 3, 3, 2 }, new double[] { -3, 0, 2 }, 1e-5)]
    public void Train_WhenTheFirstNoiseIsFarTooSmall_StillFindsTheHighestScore(double[] x, double[] y, double noise)
    {
        // two readings at the same x differ, so the score first rises steeply with the noise, and long steps can reach
        // a kernel variance so large that only its rounding explains them. The best model calls everything noise
        var start = new GaussianProcess(new Rbf(1, 1), noise);

        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 200)).Train(x, y, start);

        Assert.True(result.Converged);
        Assert.Equal(ScoreIfUnrelated(y), result.Posterior.LogMarginalLikelihood, tolerance: 1e-5);
    }

    [Fact]
    public void Train_WhenAnOptimizerWalksIntoSettingsThatFitRefuses_SaysWhy()
    {
        // these readings are far from 0, so Adam raises the variance at every step, by a factor of up to e^40
        // after five steps it is about e^118, and the rounding of that is more than the noise and the readings
        double[] x = [0, 1, 2, 3];
        double[] y = [10, 11, 12, 13];
        var trainer = new GaussianProcessTrainer(new Adam<double>(learningRate: 40, tolerance: 1e-5, maxIterations: 5));

        var exception = Assert.Throws<CalculationException>(
            () => trainer.Train(x, y, new GaussianProcess(new Rbf(1, 1), 0.1)));

        Assert.Contains("Rounding makes noise", exception.Message);
    }

    [Fact]
    public void Train_WhenFitRefusesTheStart_CanStillFindSettingsThatFit()
    {
        // this far from its center a line has a variance of 1e14, and the rounding of that hides these readings
        double[] x = [10_000_000, 10_000_001, 10_000_002, 10_000_004, 10_000_005, 10_000_007];
        double[] y = [0.1, 0.9, 1.1, 0.2, -0.6, 0.8];
        var start = new GaussianProcess(new Rbf(1, 1) + new Linear(1, 1, center: 0), 0.1);

        Assert.Throws<CalculationException>(() => start.Fit(x, y));
        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 200)).Train(x, y, start);

        Assert.True(result.Posterior.LogMarginalLikelihood > ScoreIfUnrelated(y) - 1);
    }

    [Theory]
    [InlineData(1000, 1000)]
    [InlineData(1e-6, 1e6)]
    [InlineData(1e6, 1e-6)]
    public void Train_WhenStartsComeFromTheScaleOfTheData_FindsTheSameCurveInAnyUnits(double xUnit, double yUnit)
    {
        var (x, y) = NoisySine();
        double[] scaledX = [.. x.Select(value => value * xUnit)];
        double[] scaledY = [.. y.Select(value => value * yUnit)];
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 100));

        var expected = trainer.Train(x, y, StartsFor(x, y));
        var result = trainer.Train(scaledX, scaledY, StartsFor(scaledX, scaledY));

        // the density of y is per unit of y, so each observation takes log(yUnit) off the score
        var score = expected.Posterior.LogMarginalLikelihood - y.Length * Math.Log(yUnit);
        Assert.Equal(score, result.Posterior.LogMarginalLikelihood, 1e-6);
        Assert.Equal(expected.Posterior.Predict(2.2).Mean, result.Posterior.Predict(2.2 * xUnit).Mean / yUnit, 1e-6);

        // without this, two results that learnt nothing would also agree
        Assert.True(expected.Posterior.LogMarginalLikelihood > ScoreIfUnrelated(y) + 10);
    }

    [Fact]
    public void Train_WhenTheStartIgnoresTheUnits_CanConvergeWithoutLearningAnything()
    {
        var (x, y) = NoisySine();
        double[] metres = [.. x.Select(value => 1000 * value)];
        var start = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), 0.1);

        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 100)).Train(metres, y, start);

        Assert.True(result.Converged);
        Assert.Equal(ScoreIfUnrelated(y), result.Posterior.LogMarginalLikelihood, 1e-6);
    }

    [Theory]
    [InlineData(1, 4, 0.25)]
    [InlineData(4, 1, 0.25)]
    [InlineData(4, 0.25, 1)]
    public void Train_WhenGivenSeveralStarts_KeepsTheHighestScoreInAnyOrder(double first, double second, double third)
    {
        // with one observation y = 1 and t = variance + noise, score = -1/2 * (1 / t + log(t) + log(2 * pi))
        // 1 / t + log(t) is 1 at t = 1, 1.64 at t = 4 and 2.61 at t = 0.25, so t = 1 scores highest
        double[] totals = [first, second, third];
        GaussianProcess[] starts = [.. totals.Select(t => new GaussianProcess(new Rbf(1, t / 2), t / 2))];

        var result = new GaussianProcessTrainer(StayAtStart).Train([0], [1], starts);

        Assert.Equal(0.5, result.Model.NoiseVariance, precision: 12);
    }

    [Fact]
    public void Train_WhenTheOptimizerAddsAPrior_KeepsTheLowestSum()
    {
        // as above, -score is 1/2 * (1 / t + log(t)) plus a constant: 0.5 for t = 1, and 0.82 for t = 4
        // a normal prior on log(noise) around log(2) adds log(noise / 2)^2 / 2: 0.96 for a noise of 0.5, and 0 for 2
        // so the first start has the higher score, but the second has the lower sum, 0.82 against 1.46
        GaussianProcess[] starts = [new(new Rbf(1, 0.5), 0.5), new(new Rbf(1, 2), 2)];
        var optimizer = new StayAndAdd(logSettings => Math.Pow(logSettings[2] - Math.Log(2), 2) / 2);

        var result = new GaussianProcessTrainer(optimizer).Train([0], [1], starts);

        Assert.Equal(2, result.Model.NoiseVariance, precision: 12);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Train_WhenAnOptimizerReturnsAValueThatIsNotFinite_LeavesThatStartOut(double value)
    {
        // no number is below NaN, so a first result with that value would never be replaced
        GaussianProcess[] starts = [new(new Rbf(1, 2), 2), new(new Rbf(1, 0.5), 0.5)];
        var optimizer = new StayAndAdd(logSettings => logSettings[2] > 0 ? value : 0);
        var trainer = new GaussianProcessTrainer(optimizer);

        Assert.Equal(0.5, trainer.Train([0], [1], starts).Model.NoiseVariance, precision: 12);
        Assert.Throws<CalculationException>(() => trainer.Train([0], [1], starts[0]));
    }

    [Fact]
    public void Train_WhenBestStartDidNotConverge_KeepsItAndSaysSo()
    {
        // with a length scale far below the gap, the observations are unrelated. The best total variance for them is
        // 1^2 = 0.5 + 0.5, so this start is already at a maximum
        // at a length scale of 1, each helps to explain the other, which scores higher
        var stuck = new GaussianProcess(new Rbf(0.01, 0.5), 0.5);
        var related = new GaussianProcess(new Rbf(1, 0.5), 0.5);
        var trainer = new GaussianProcessTrainer(StayAtStart);

        var result = trainer.Train([0, 1], [1, 1], [stuck, related]);

        Assert.True(trainer.Train([0, 1], [1, 1], stuck).Converged);
        Assert.False(result.Converged);
        Assert.Equal(1, Assert.IsType<Rbf>(result.Model.Kernel).LengthScales[0], precision: 12);
    }

    [Fact]
    public void Train_WhenSomeStartsFailNumerically_KeepsTheBestOfTheOthers()
    {
        var good = new GaussianProcess(new Rbf(1, 1), 0.1);
        var trainer = new GaussianProcessTrainer(StayAtStart);

        var result = trainer.Train([0, 0], [1, 2], [TooLittleNoise, good, TooLittleNoise]);

        Assert.Equal(0.1, result.Model.NoiseVariance, precision: 12);
    }

    [Fact]
    public void Train_WhenGivenSeveralStarts_ListsTheScoreOfEachAndWhichOneWon()
    {
        // one observation y = 1 has -score = 1/2 * (1 / t + log(t) + log(2 * pi)), where t = variance + noise
        double[] totals = [4, 1, 0.25];
        GaussianProcess[] starts = [.. totals.Select(t => new GaussianProcess(new Rbf(1, t / 2), t / 2))];

        var result = new GaussianProcessTrainer(StayAtStart).Train([0], [1], starts);

        Assert.Equal(1, result.BestStart);
        Assert.Same(result.Optimization, result.Starts[1].Optimization);
        Assert.All(totals.Zip(result.Starts), pair =>
        {
            var (t, start) = pair;
            var expected = 0.5 * (1 / t + Math.Log(t) + Math.Log(2 * Math.PI));

            Assert.Equal(expected, start.Optimization!.Value, precision: 12);
            Assert.Null(start.Failure);
        });
    }

    [Fact]
    public void Train_WhenAStartFails_SaysWhyInItsPlace()
    {
        // the first two are left out: one has too little noise, and the other gets a value of NaN
        GaussianProcess[] starts = [TooLittleNoise, new(new Rbf(1, 2), 2), new(new Rbf(1, 0.5), 0.5)];
        var optimizer = new StayAndAdd(logSettings => logSettings[2] > 0 ? double.NaN : 0);

        var result = new GaussianProcessTrainer(optimizer).Train([0, 0], [1, 2], starts);

        Assert.Equal(2, result.BestStart);
        Assert.Contains("far from what the model expects", result.Starts[0].Failure);
        Assert.Contains("was not finite", result.Starts[1].Failure);
        Assert.Null(result.Starts[1].Optimization);
        Assert.Null(result.Starts[2].Failure);
    }

    [Fact]
    public void Train_WhenEveryStartFailsNumerically_ThrowsCalculationException()
    {
        var trainer = new GaussianProcessTrainer(StayAtStart);

        var exception = Assert.Throws<CalculationException>(
            () => trainer.Train([0, 0], [1, 2], [TooLittleNoise, TooLittleNoise]));

        Assert.Contains("failed from every start", exception.Message);
        Assert.Contains("far from what the model expects", exception.Message);
        Assert.Contains("larger noise variance", exception.Message);
    }

    [Fact]
    public void Train_WhenThereAreNoStarts_ThrowsArgumentException()
    {
        var trainer = new GaussianProcessTrainer(StayAtStart);

        Assert.Throws<ArgumentException>("starts", () => trainer.Train([0], [1], starts: []));
    }

    [Theory]
    [InlineData(TerminationReason.Converged, true)]
    [InlineData(TerminationReason.MaximumIterations, false)]
    [InlineData(TerminationReason.NoFurtherProgress, false)]
    public void Converged_WhenOptimizerStops_IsTrueOnlyWhenItReportsConverged(TerminationReason reason, bool expected)
    {
        var trainer = new GaussianProcessTrainer(new FixedOptimizer(reason));

        var result = trainer.Train([0], [1], new GaussianProcess(new Rbf(1, 1), 0.1));

        Assert.Equal(expected, result.Converged);
    }

    [Fact]
    public void Train_WhenKernelTakesAnotherNumberOfInputs_ThrowsNamingIt()
    {
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-4, 100));
        var model = new GaussianProcess(new Rbf(1, 1), 0.1);

        var exception = Assert.Throws<ArgumentException>(() => trainer.Train(new Matrix<double>(2, 2), [1, 2], model));

        Assert.Contains("Rbf is 1", exception.Message);
    }

    /// <summary>The starts that the README takes from the data.</summary>
    private static GaussianProcess[] StartsFor(double[] x, double[] y)
    {
        var range = x.Max() - x.Min();
        var variance = y.SampleVariance();
        double[] lengthScales = [range / 50, range / 10, range / 2];

        return [.. lengthScales.Select(l => new GaussianProcess(new Rbf(l, variance), variance / 10))];
    }

    /// <summary>The highest score of a model that says that no observation tells anything about another.</summary>
    private static double ScoreIfUnrelated(double[] y)
    {
        // Ky = t * I, so score = -1/2 * (sum(y^2) / t + n * log(t) + n * log(2 * pi)), and the best t is sum(y^2) / n
        var t = y.Sum(value => value * value) / y.Length;

        return -y.Length / 2.0 * (1 + Math.Log(2 * Math.PI * t));
    }

    private static GradientDescent<double> OneSmallStep => new(0.01, 1e-8, maxIterations: 1);

    /// <summary>No iterations, so the result is the start itself.</summary>
    private static Bfgs<double> StayAtStart => new(1e-5, maxIterations: 0);

    /// <summary>
    /// Two observations at the same x give a matrix of ones. 1 + 1e-20 rounds to 1, so it has no Cholesky factor.
    /// </summary>
    private static GaussianProcess TooLittleNoise => new(new Rbf(1, 1), 1e-20);

    private static (double[] X, double[] Y) FiveScaledWaves()
    {
        var random = new Random(1);
        double[] x = [.. Enumerable.Range(0, 100).Select(i => i / 99.0)];
        double[] y = [.. x.Select(value => Math.Sin(2 * Math.PI * 5 * value) + 0.05 * (2 * random.NextDouble() - 1))];

        return (Scaling.Fit(x).Apply(x), Scaling.Fit(y).Apply(y));
    }

    private static (double[] X, double[] Y) NoisySine()
    {
        var random = new Random(7);
        double[] x = [.. Enumerable.Range(0, 20).Select(i => 0.5 * i)];

        return (x, [.. x.Select(value => Math.Sin(value) + 0.2 * (2 * random.NextDouble() - 1))]);
    }

    private sealed class CountingOptimizer(IGradientOptimizer<double> optimizer) : IGradientOptimizer<double>
    {
        public int Evaluations { get; private set; }

        public OptimizationResult<double> Minimize(
            Func<Vector<double>, Evaluation<double>> objective,
            ReadOnlySpan<double> initial) =>
            optimizer.Minimize(position =>
            {
                Evaluations++;
                return objective(position);
            }, initial);
    }

    private sealed class FixedOptimizer(TerminationReason reason = TerminationReason.MaximumIterations)
        : IGradientOptimizer<double>
    {
        public Vector<double> Initial { get; private set; } = new(0);
        public Vector<double> Final { get; } = Vector<double>.From([Math.Log(0.5), Math.Log(2), Math.Log(0.25)]);

        public OptimizationResult<double> Minimize(
            Func<Vector<double>, Evaluation<double>> objective,
            ReadOnlySpan<double> initial)
        {
            Initial = Vector<double>.From(initial);
            var evaluation = objective(Final);

            return new OptimizationResult<double>(Final, evaluation.Value, evaluation.Gradient, 7, reason);
        }
    }

    /// <summary>Stops at the start, and adds a term of its own to the objective, such as a prior.</summary>
    private sealed class StayAndAdd(Func<Vector<double>, double> term) : IGradientOptimizer<double>
    {
        public OptimizationResult<double> Minimize(
            Func<Vector<double>, Evaluation<double>> objective,
            ReadOnlySpan<double> initial)
        {
            var position = Vector<double>.From(initial);
            var (value, gradient) = objective(position);

            return new OptimizationResult<double>(
                position, value + term(position), gradient, 0, TerminationReason.MaximumIterations);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-2000)] // the same readings, counted from the year 2000
    public void Train_WhenAKernelHasASettingThatIsNotALog_StillFindsIt(int shift)
    {
        // the readings step up between 2007 and 2008. exp(2008) is infinite, but nothing takes it
        double[] years = [.. Enumerable.Range(1990, 30).Select(year => year + shift)];
        double[] readings = [.. years.Select(year => year < 2008 + shift ? 1.0 : 3.0)];
        var model = new GaussianProcess(new StepNear(2006 + shift), 0.01);

        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-3, 100)).Train(years, readings, model);

        Assert.Equal(TerminationReason.Converged, result.Optimization.Reason);
        Assert.InRange(result.Model.Kernel.LogSettings[0] - shift, 2007, 2008);
    }

    [Fact]
    public void Train_WhenAKernelReadsPastItsSettings_ShowsThatMistake()
    {
        // the kernel has one setting, and reads two. That is not a step that was too long, so more noise cannot help
        var model = new GaussianProcess(new ReadsTwoSettings(), 0.1);
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-3, 100));

        var exception = Assert.Throws<ArgumentOutOfRangeException>(() => trainer.Train([0, 1], [1, 2], model));

        Assert.Contains(nameof(ReadsTwoSettings), exception.StackTrace);
    }

    private sealed class ReadsTwoSettings : Kernel
    {
        public override int SettingCount => 1;
        public override Vector<double> LogSettings => [0];

        public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) => x1[0] == x2[0] ? 1 : 0;

        public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) =>
            logSettings.Slice(1, 1)[0] > 0 ? this : new ReadsTwoSettings();

        public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
        {
            destination[0] = 0;
        }
    }

    /// <summary>A constant and a smooth step up near a year. The year can be any number, so it is not a log.</summary>
    private sealed class StepNear(double year) : Kernel
    {
        public override int SettingCount => 1;
        public override Vector<double> LogSettings => [year];

        public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) =>
            1 + 4 * Height(x1[0]) * Height(x2[0]);

        public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) => new StepNear(logSettings[0]);

        public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
        {
            // h = 1 / (1 + exp(year - x)), so dh/dyear = -h * (1 - h), and the product rule gives the rest
            var (h1, h2) = (Height(x1[0]), Height(x2[0]));
            destination[0] = -4 * h1 * h2 * (1 - h1 + (1 - h2));
        }

        private double Height(double x) => 1 / (1 + Math.Exp(year - x));
    }
}
