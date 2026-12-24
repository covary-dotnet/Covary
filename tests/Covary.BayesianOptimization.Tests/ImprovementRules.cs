using Covary.GaussianProcesses;
using Covary.Numerics.Calculus;
using Covary.Tests;
using QuickCheck;

namespace Covary.BayesianOptimization.Tests;

public class ImprovementRules
{
    [Fact]
    public void LogExpected_ForAnyPrediction_IsTheLogOfTheAverageGain() =>
        Property.ForAll(
            Generate.Between(-400, 100).Select(tenths => tenths / 10.0),
            HardNumbers.Unit,
            HardNumbers.Offset,
            (z, deviation, best) =>
            {
                Property.Cover(z < -30, 10, "far below the best");
                best *= deviation;
                var prediction = new Prediction(best + z * deviation, deviation * deviation);
                z = (prediction.Mean - best) / prediction.StandardDeviation; // far from 0 the sum above is rounded

                // the average of max(z + u, 0) for a normal u, which for z > 0 is z more than for -z
                var log = LogGainBelow(-Math.Abs(z));
                if (z > 0) log = Math.Log(z + Math.Exp(log));

                Assert.Equal(
                    Math.Log(prediction.StandardDeviation) + log, Improvement.LogExpected(prediction, best), 2e-5);
            }).CheckOn(300);

    [Fact]
    public void LogExpected_WhenTheMeanRises_NeverFalls() =>
        Property.ForAll(
            Generate.Between(-400_000, 100_000).Select(steps => steps / 1e4),
            Generate.Between(1, 9),
            (z, power) =>
            {
                // the two orders of the search depend on this, also where the formula changes
                var higher = z + Math.Pow(10, -power);

                Assert.InRange(
                    Improvement.LogExpected(new Prediction(higher, 1), best: 0),
                    Improvement.LogExpected(new Prediction(z, 1), best: 0) - 1e-12 * z * z,
                    double.PositiveInfinity);
            }).CheckOn(300);

    /// <summary>
    /// The log of the integral of t * density(t - z) over t > 0, for z of 0 or less. The density is
    /// density(z) * exp(z * t - t^2 / 2), so what can round to 0 stays outside as a log.
    /// </summary>
    private static double LogGainBelow(double z)
    {
        var width = 1 / (1 - z);
        var rest = Integral.Between(s => s * Math.Exp(z * s * width - Math.Pow(s * width, 2) / 2), 0, 40);

        return -z * z / 2 - Math.Log(2 * Math.PI) / 2 + Math.Log(rest * width * width);
    }
}
