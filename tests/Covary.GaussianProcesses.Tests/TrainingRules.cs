using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;
using Covary.Tests;
using QuickCheck;

namespace Covary.GaussianProcesses.Tests;

public class TrainingRules
{
    [Fact]
    public void Train_FromTheAdvisedStart_EndsWhereNoSettingCanBeImproved() =>
        Property.ForAll(HardReadings.Draw(), readings =>
        {
            // only the readings are used, and not the model drawn with them
            var (x, y) = (readings.X, readings.Y);
            var (range, variance) = (x.Max() - x.Min(), y.Length > 1 ? y.SampleVariance() : 0);
            Property.Assume(range > 0 && variance > 0);

            // the start that the remarks of GaussianProcessTrainer advise
            var start = new GaussianProcess(new Matern52(range / 10, variance), variance / 10);
            var result = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 200)).Train(x, y, start);

            var highest = result.Posterior.LogMarginalLikelihood;
            Assert.InRange(highest, start.Fit(x, y).LogMarginalLikelihood - 1e-9, double.PositiveInfinity);
            Property.Cover(result.Converged, 95, "converged");
            if (!result.Converged) return;

            // a hundredth more or less of each setting. A slope of 1e-5 gives 1e-7, and the rest is for a score that
            // bends upwards, where training may stay if the start is almost level
            var settings = result.Model.LogSettings;
            for (var s = 0; s < settings.Length; s++)
            {
                foreach (var step in new[] { -0.01, 0.01 })
                {
                    var moved = settings[..];
                    moved[s] += step;
                    var score = result.Model.WithLogSettings(moved).Fit(x, y).LogMarginalLikelihood;
                    Assert.InRange(score, double.NegativeInfinity, highest + 1e-5);
                }
            }
        }).CheckOn(40);
}
