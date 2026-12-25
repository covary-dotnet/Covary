using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.GaussianProcesses.Tests;

/// <summary>Both sides of the standard errors and the numbers of points that a model takes.</summary>
public class StandardErrorLimitsTests
{
    private static readonly Kernel[] Kernels = [new Rbf(1, 1), new Matern52(1, 1)];

    [Fact]
    public void Fit_ForStandardErrorsInAnyUnits_WeighsReadingsByTheirPrecisions()
    {
        // 1 +- 1, 5 +- root(3) and the prior 0 +- root(3) have the precisions 1, 1/3 and 1/3, together 5/3
        // so the variance is 3/5, and the mean is (1 * 1 + 5 * 1/3) * 3/5 = 1.6
        foreach (var (width, height) in UnitPairs)
            foreach (var start in new[] { 0, 1e6 * width })
                foreach (var kernel in new Kernel[]
                             { new Rbf(width, 3 * height * height), new Matern52(width, 3 * height * height) })
                {
                    var (mean, variance) = new GaussianProcess(kernel, noiseVariance: 0)
                        .Fit([start, start], [height, 5 * height], [height, Math.Sqrt(3) * height]).Predict(start);

                    Assert.Equal(1.6, mean / height, 1e-12);
                    Assert.Equal(0.6, variance / (height * height), 1e-12);
                }
    }

    [Fact]
    public void FitAndPredictObservation_ForErrorsOfAnySize_NeedOneAboveZeroWithAFiniteSquare()
    {
        foreach (var kernel in Kernels)
        {
            // the variance of the reading 1 is 1 + error^2, so the curve takes 1 / (1 + error^2) of it
            Posterior Fit(double error) => new GaussianProcess(kernel, noiseVariance: 0).Fit([0], [1], [error]);
            var posterior = Fit(1);

            foreach (var error in new[] { double.Epsilon, 1e-6, 1, 1e6, 1.3e154 })
            {
                Assert.Equal(1 / (1 + error * error), Fit(error).Predict(0).Mean, 1e-14);
                Assert.Equal(
                    1, posterior.PredictObservation(0, error).Variance / (0.5 + error * error), 1e-14);
            }

            foreach (var error in new[] { 0, -double.Epsilon, -1e-6, -1e6 })
            {
                Assert.Throws<ArgumentException>("standardErrors", () => Fit(error));
                Assert.Throws<ArgumentException>("standardError", () => posterior.PredictObservation(0, error));
            }

            // the square of 1.4e154 is 1.96e308, past the largest double
            Assert.Throws<CalculationException>(() => Fit(1.4e154));
            Assert.Throws<CalculationException>(() => posterior.PredictObservation(0, 1.4e154));
        }
    }

    [Fact]
    public void CheckRoomForPairs_WhenAMatrixIsFull_RefusesOnePointMore()
    {
        // 46,340^2 is the last square below 2^31. Predicting that many would take 17 GB, so only ask for the check
        GaussianProcess.CheckRoomForPairs(new Matrix<double>(46_340, 1), "points");
        Assert.Throws<ArgumentException>(
            "points", () => GaussianProcess.CheckRoomForPairs(new Matrix<double>(46_341, 1), "points"));
    }
}
