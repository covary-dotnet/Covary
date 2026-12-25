using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.GaussianProcesses.Tests;

/// <summary>Both sides of the starts and steps that training takes, where the score is known.</summary>
public class TrainingLimitsTests
{
    // rounding makes noise of 2.2e-15 of the variance, and Fit refuses more than y^2 / 100, so above 4.54e12 * y^2
    private const double Allowed = 4.5e12;
    private const double Refused = 4.6e12;

    private static readonly GaussianProcessTrainer StayAtStart = new(new Bfgs<double>(1e-5, maxIterations: 0));

    [Fact]
    public void Evaluate_WhenASearchReachesSettingsThatFitRefuses_StopsOnlyIfTheStartFits()
    {
        foreach (var (width, height) in UnitPairs)
        {
            Vector<double> Settings(double variance) =>
                [Math.Log(width), Math.Log(variance * height * height), Math.Log(1e-6 * height * height)];
            NegativeLogMarginalLikelihood From(double variance)
            {
                var start = new GaussianProcess(new Rbf(1, 1), 1).WithLogSettings(Settings(variance));
                var objective = new NegativeLogMarginalLikelihood(
                    start, Matrix<double>.FromColumns([1e6 * width]), [height]);
                Assert.Equal(Score(variance, height), objective.Evaluate(Settings(variance)).Value, 1e-9);

                return objective;
            }

            var good = From(1);
            Assert.Equal(Score(Allowed, height), good.Evaluate(Settings(Allowed)).Value, 1e-9);
            Assert.Throws<CalculationException>(() => good.Evaluate(Settings(Refused)));

            var bad = From(Refused);
            Assert.Equal(Score(1e15, height), bad.Evaluate(Settings(1e15)).Value, 1e-9);
            Assert.Equal(Score(1, height), bad.Evaluate(Settings(1)).Value, 1e-9);
        }
    }

    [Fact]
    public void Train_WhenSomeStartsCannotBeUsed_CountsThemAndKeepsTheBestOfTheOthers()
    {
        foreach (var (width, height) in UnitPairs)
        {
            TrainingResult Train(params double[] variances) => StayAtStart.Train(
                [1e6 * width],
                [height],
                [.. variances.Select(v => new GaussianProcess(
                    new Rbf(width, v * height * height), 1e-6 * height * height))]);

            // 1 / v + log(v) is lowest at v = 1
            var result = Train(Refused, Allowed, 1, 1e15, 10);

            Assert.Equal([true, false, false, true, false], result.Starts.Select(start => start.Failure is not null));
            Assert.Equal(2, result.BestStart);
            Assert.Equal(Score(Allowed, height), result.Starts[1].Optimization!.Value, 1e-9);
            Assert.Equal(1, result.Posterior.Predict(1e6 * width).Mean / height, 1e-5);

            Assert.Equal(0, Train(Allowed).BestStart);
            var error = Assert.Throws<CalculationException>(() => Train(Refused, 1e15));
            Assert.Contains("failed from every start", error.Message);
        }
    }

    [Fact]
    public void Train_ForAStartWithTheLeastNoise_NeedsMoreThanZero()
    {
        foreach (var height in Units)
        {
            TrainingResult Train(double noise) => StayAtStart.Train(
                [0, 1000], [height, -height], new GaussianProcess(new Rbf(1, height * height), noise));

            Assert.Equal(-1, Train(double.Epsilon).Posterior.Predict(1000).Mean / height, 1e-12);
            Assert.Throws<ArgumentException>("starts", () => Train(0));
        }
    }

    /// <summary>-log of the density of y = height, which has a mean of 0 and the variance of curve and noise.</summary>
    private static double Score(double variance, double height)
    {
        var total = variance + Math.Max(1e-6, 2.2e-15 * variance);

        return (1 / total + Math.Log(2 * Math.PI * total)) / 2 + Math.Log(height);
    }
}
