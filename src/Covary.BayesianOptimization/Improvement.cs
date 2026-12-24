using Covary.GaussianProcesses;
using Covary.Numerics.Distributions;

namespace Covary.BayesianOptimization;

/// <summary>How much better than the best so far a point is likely to be, where a higher score is better.</summary>
internal static class Improvement
{
    // at z = -30 the area below z is about 1e-197, and near z = -38 it rounds to 0
    private const double FarBelow = -30;

    /// <summary>
    /// The log of the expected improvement, which puts points in the same order. It still tells them apart where the
    /// improvement itself would round to 0.
    /// </summary>
    public static double LogExpected(Prediction prediction, double best)
    {
        // the score is a normal: score = mean + s * u, where u has a mean of 0 and a variance of 1
        // improvement = max(score - best, 0) = s * max(z + u, 0), where z = (mean - best) / s
        // it is above 0 where u > -z, so the average is the integral of s * (z + u) * density(u) from -z upwards
        //     z * density(u) integrates to z * area(z), as the area above -z is the area below z
        //     u * density(u) integrates to density(z), as it is the derivative of -density(u)
        // expected improvement = s * (z * area(z) + density(z))
        //
        // for best = 7, a mean of 7 and s = 1 give 0.40, while a safer 7.2 and s = 0.1 give 0.20
        var s = prediction.StandardDeviation;
        if (s == 0) return Math.Log(Math.Max(prediction.Mean - best, 0));

        var z = (prediction.Mean - best) / s;
        var standard = Normal.FromStandardDeviation(0, 1);

        // far below the best the two parts almost cancel, and leave density(z) * (1 / z^2 - 3 / z^4 + 15 / z^6 - ...)
        // two terms keep the order right across FarBelow
        if (z < FarBelow) return Math.Log(s) + standard.LogDensity(z) + Math.Log((1 - 3 / (z * z)) / (z * z));

        return Math.Log(s) + Math.Log(z * standard.CumulativeProbability(z) + standard.Density(z));
    }
}
