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

                // below -30 the formula is a series that stops before 15 / z^4, which is 2e-5 there
                Assert.Equal(
                    Math.Log(prediction.StandardDeviation) + log,
                    Improvement.LogExpected(prediction, best),
                    z < -30 ? 2e-5 : 1e-9);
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
