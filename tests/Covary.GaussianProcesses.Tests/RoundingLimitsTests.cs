using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;
using Covary.Numerics;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.GaussianProcesses.Tests;

/// <summary>Both sides of where rounding would decide the curve, for readings with an answer that is known.</summary>
public class RoundingLimitsTests
{
    [Theory]
    [InlineData(1, 0, 4.54e12)]
    [InlineData(4, 0, 5.68e11)]
    [InlineData(1, 0.1, 5e13)]
    public void Fit_WhenTheKernelVarianceIsFarTooLarge_AnswersUntilRoundingIsATenthOfY(
        int count, double noise, double limit)
    {
        // rounding makes noise of 2.2e-15 * n * root(n) of the variance. More than y^2 / 100 above the given noise is
        // refused: 0.01 / 2.2e-15 = 4.54e12 for n = 1, an eighth of that for 4, and 0.11 / 2.2e-15 = 5e13
        foreach (var (width, height) in UnitPairs)
            foreach (var start in new[] { 0, 1e6 })
                foreach (var constant in new[] { 0, 1000 })
                    foreach (var kernel in new Func<double, double, Kernel>[]
                                 { (l, v) => new Rbf(l, v), (l, v) => new Matern52(l, v) })
                    {
                        // too far apart to tell anything about each other, so the curve goes to each of them
                        double[] x = [.. Enumerable.Range(0, count).Select(i => width * (start + 1000 * i))];
                        double[] y = [.. x.Select(_ => height * (constant + 1))];
                        Posterior Fit(double variance) => new GaussianProcess(
                            kernel(width, variance * height * height),
                            noise * height * height,
                            new ConstantMean(constant * height)).Fit(x, y);

                        Assert.Equal(constant + 1, Fit(0.98 * limit).Predict(x[^1]).Mean / height, 1e-9);
                        var error = Assert.Throws<CalculationException>(() => Fit(1.02 * limit));
                        Assert.Contains("Rounding makes noise", error.Message);
                    }
    }

    [Fact]
    public void Fit_WhenALineIsFarFromItsCenter_AnswersUntilRoundingIsATenthOfY()
    {
        foreach (var (width, height) in UnitPairs)
        {
            // y = -1 and 1, at a distance of d - 1 and d + 1 from the center. The variance is 2 * d^2 there, and
            // 6.2e-15 of that is y^2 / 100 at d = 897,000
            double AtTheSecond(double d, double center)
            {
                var slopeVariance = height * height / (width * width);
                var line = new Linear(slopeVariance, d * d * height * height, center * width);

                return new GaussianProcess(line, noiseVariance: 0)
                    .Fit([(d - 1) * width, (d + 1) * width], [-height, height])
                    .Predict((d + 1) * width).Mean / height;
            }

            Assert.Equal(1, AtTheSecond(880_000, center: 0), 0.1);
            Assert.Throws<CalculationException>(() => AtTheSecond(914_000, center: 0));
            Assert.Equal(1, AtTheSecond(914_000, center: 914_000), 1e-2);
        }
    }

    [Theory]
    [InlineData(2, 1, 0, 7.62)] // root(58), where all the misses together are too many
    [InlineData(20, 1, 0, 10)] // where one is
    [InlineData(100, 50, 0, 3)] // all again
    [InlineData(2, 1, 4, 60.9)] // 4 times the noise of rounding, and root(58 * 4^3)
    public void FitAndTrain_WhenTwoReadingsAtOneXDiffer_AllowWhatRoundingCouldHide(
        int count, int pairs, double noise, double limit)
    {
        // the curve goes between two readings that differ by d, so it misses each by d / 2. If N is the noise and R the
        // part of rounding, (d / 2 * R / N)^2 / N may be 25 for one, and 2n + 25 for all. The limit is d / root(R)
        var rounding = 2.2e-15 * count * Math.Sqrt(count);
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, maxIterations: 0));

        foreach (var (width, height) in UnitPairs)
            foreach (var kernel in new Kernel[]
                         { new Rbf(width, height * height), new Matern52(width, height * height) })
            {
                double[] x = [.. Enumerable.Range(0, count)
                    .Select(i => 1000 * width * (i < 2 * pairs ? i / 2 : i))];
                var model = new GaussianProcess(kernel, Math.Max(noise * rounding, 1e-20) * height * height);
                double[] Y(double d) => [.. x.Select((_, i) => height * (i < 2 * pairs && i % 2 == 1 ? 1 + d : 1))];

                var allowed = 0.95 * limit * Math.Sqrt(rounding);
                var posterior = model.Fit(x, Y(allowed));
                var trained = trainer.Train(x, Y(allowed), model).Posterior;
                Assert.Equal(1 + allowed / 2, posterior.Predict(0).Mean / height, 0.1 * allowed);
                Assert.Equal(1 + allowed / 2, trained.Predict(0).Mean / height, 0.1 * allowed);

                // without the first reading, the second is all there is to know at this x
                var alone = posterior.PredictLeaveOneOut()[0];
                Assert.Equal(1 + allowed, alone.Mean / height, 0.1 * allowed);
                var used = rounding * Math.Max(noise, 1);
                Assert.Equal(1, alone.Variance / (2 * used * height * height), 0.1);

                var refused = Y(1.05 * limit * Math.Sqrt(rounding));
                var error = Assert.Throws<CalculationException>(() => model.Fit(x, refused));
                Assert.Contains("far from what the model expects", error.Message);
                Assert.Throws<CalculationException>(() => trainer.Train(x, refused, model));
            }
    }

    [Fact]
    public void Fit_WhenAReadingIsAtTheMean_AllowsForItsLastDigits()
    {
        // 2.2e-16 is a last digit. Up to 1e-15 of y, the distance to the mean is only rounding
        foreach (var height in Units)
        {
            double Fit(double digits) => new GaussianProcess(
                    new Rbf(1, height * height), noiseVariance: 0, new ConstantMean(height))
                .Fit([0], [height * (1 + digits * 2.2204e-16)]).Predict(0).Mean / height;

            Assert.Equal(1, Fit(0));
            Assert.Equal(1, Fit(3), 1e-15);
            Assert.Throws<CalculationException>(() => Fit(6));
        }
    }

    [Fact]
    public void Fit_ForExactReadingsOfASmoothCurve_IsNeverRefused()
    {
        foreach (var (width, height) in UnitPairs)
            foreach (var start in new[] { 0, 1e6 })
                foreach (var count in new[] { 5, 9, 20, 50 })
                {
                    // sin(t) for t from 0 to 6, where t is what is left of x after its rounding
                    double T(double x) => x / width - start;
                    double[] x = [.. Enumerable.Range(0, count).Select(i => width * (start + 6.0 * i / (count - 1)))];
                    double[] y = [.. x.Select(at => height * Math.Sin(T(at)))];

                    var posterior = new GaussianProcess(new Rbf(width, height * height), noiseVariance: 0).Fit(x, y);

                    var between = width * (start + 2.9);
                    var (mean, variance) = posterior.Predict(between);
                    Assert.Equal(Math.Sin(T(between)), mean / height, 3 * Math.Sqrt(variance) / height);
                    Assert.Equal(Math.Sin(T(x[1])), posterior.Predict(x[1]).Mean / height, 1e-6);
                }
    }

    [Fact]
    public void Fit_WhenARandomWalkIsReadAtItsStart_NeedsOnlyALittleNoise()
    {
        foreach (var (width, height) in UnitPairs)
        {
            // the variance is 0 at x = 0, so rounding makes no noise there. Between two readings the walk is a line
            var walk = new FunctionKernel((a, b) => height * height * Math.Min(a, b) / width);
            double Fit(double noise) => new GaussianProcess(walk, noise * height * height)
                .Fit([0, width], [0, height]).Predict(width / 2).Mean / height;

            Assert.Equal(0.5, Fit(1e-12), 1e-9);
            var error = Assert.Throws<CalculationException>(() => Fit(0));
            Assert.Contains("noise variance is too small", error.Message);
        }
    }
}
