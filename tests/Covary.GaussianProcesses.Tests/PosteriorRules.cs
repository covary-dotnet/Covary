using Covary.GaussianProcesses.Kernels;
using Covary.Tests;
using QuickCheck;

namespace Covary.GaussianProcesses.Tests;

public class PosteriorRules
{
    [Fact]
    public void Fit_ForEveryKernel_AgreesWithLearningOneReadingAtATime() =>
        Property.ForAll(HardReadings.Draw(), readings =>
        {
            CoverHardOnes(readings);
            var model = readings.Model();
            double[] noise = [.. readings.X.Select(_ => model.NoiseVariance)];

            // at a reading, between two, twice at one point, and far outside
            double[] points = [.. new[] { readings.Readings[0].At, 0.1, 0.1, 40 }.Select(readings.XAt)];
            var expected = OneAtATime.Fit(model.Kernel, readings.X, readings.Y, noise, points);

            AssertSame(expected, model.Fit(readings.X, readings.Y), points, model.Kernel);
        }).CheckOn(300);

    [Fact]
    public void Fit_WithStandardErrors_AgreesWithLearningOneReadingAtATime() =>
        Property.ForAll(HardReadings.Draw(), readings =>
        {
            var model = readings.Model();
            double[] noise = [.. readings.StandardErrors.Select(error => model.NoiseVariance + error * error)];

            double[] points = [.. new[] { readings.Readings[0].At, 0.1 }.Select(readings.XAt)];
            var expected = OneAtATime.Fit(model.Kernel, readings.X, readings.Y, noise, points);

            AssertSame(expected, model.Fit(readings.X, readings.Y, readings.StandardErrors), points, model.Kernel);
        }).CheckOn(200);

    [Fact]
    public void PredictLeaveOneOut_ForEveryKernel_AgreesWithAFitWithoutThatReading() =>
        Property.ForAll(HardReadings.Draw(), Generate.Between(0, 7), (readings, drawn) =>
        {
            CoverHardOnes(readings);
            var model = readings.Model();
            var (x, y) = (readings.X, readings.Y);
            double[] noise = [.. x.Select(_ => model.NoiseVariance)];

            var i = drawn % x.Length;
            var prediction = model.Fit(x, y).PredictLeaveOneOut()[i];

            // the prediction is of a reading, so it has the noise of one
            var expected = OneAtATime.Fit(model.Kernel, x, y, noise, points: [x[i]], skip: i);
            var deviation = Math.Sqrt(expected.Covariance[0, 0] + noise[i]);

            AssertClose(expected.Mean[0], prediction.Mean, readings.UnitY, limit: 1e-6);
            Assert.Equal(1, prediction.StandardDeviation / deviation, 1e-7);
        }).CheckOn(200);

    [Fact]
    public void ScoreGradient_ForEveryKernel_IsHowMuchTheScoreMoves() =>
        Property.ForAll(HardReadings.Draw(leastNoise: 0.1), readings =>
        {
            var model = readings.Model();
            var settings = model.LogSettings;
            double Score(int s, double nudge)
            {
                var moved = settings[..];
                moved[s] += nudge;
                return model.WithLogSettings(moved).Fit(readings.X, readings.Y).LogMarginalLikelihood;
            }

            var gradient = model.Fit(readings.X, readings.Y).ScoreGradient();

            for (var s = 0; s < settings.Length; s++)
            {
                // the score at four places cancels all but nudge^4 / 30 of its fifth slope. That slope can be 5e10 for
                // a short period, which leaves 2e-7. Rounding leaves about 1e-8
                var near = (Score(s, 1e-4) - Score(s, -1e-4)) / 2e-4;
                var far = (Score(s, 2e-4) - Score(s, -2e-4)) / 4e-4;
                Assert.Equal((4 * near - far) / 3, gradient[s], 1e-5 * (1 + Math.Abs(gradient[s])));
            }
        }).CheckOn(50);

    private static void CoverHardOnes(HardReadings readings)
    {
        Property.Cover(readings.Readings.DistinctBy(reading => reading.At).Count() < readings.Readings.Length, 10,
            "two at the same x");
        Property.Cover(readings.Noise <= 1e-6, 10, "almost no noise");
        Property.Cover(Math.Abs(readings.Start) >= 1e6 * readings.UnitX, 20, "small beside large");
    }

    /// <summary>
    /// Each point is judged by the deviation of the curve there before any reading. Far out, that of a line is large.
    /// </summary>
    private static void AssertSame(OneAtATime expected, Posterior actual, double[] points, Kernel kernel)
    {
        AssertClose(expected.Score, actual.LogMarginalLikelihood, 1);
        double[] size = [.. points.Select(at => Math.Sqrt(kernel.Covariance(at, at)))];

        var joint = actual.PredictJoint(points);
        for (var i = 0; i < points.Length; i++)
        {
            var single = actual.Predict(points[i]);
            AssertClose(expected.Mean[i], single.Mean, size[i], limit: 1e-6);
            AssertClose(expected.Mean[i], joint.Mean[i], size[i], limit: 1e-6);
            AssertClose(expected.Covariance[i, i], single.Variance, size[i] * size[i]);

            for (var j = 0; j < points.Length; j++)
            {
                AssertClose(expected.Covariance[i, j], joint.Covariance[i, j], size[i] * size[j]);
            }
        }
    }

    // noise of 1e-6 of the variance leaves 10 of the 16 digits. A mean can lose 3 more, where close readings differ
    private static void AssertClose(double expected, double actual, double size, double limit = 1e-7) =>
        Assert.Equal(expected, actual, limit * (size + Math.Abs(expected)));
}
