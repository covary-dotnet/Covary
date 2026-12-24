using System.Numerics;
using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests;

/// <summary>
/// The posterior worked out slowly, to 90 decimal places: it learns from one reading at a time. It needs no matrix to
/// be factorised and no curve to be followed, so it shares no step with Fit.
/// </summary>
/// <remarks>
/// Mean and Covariance are those of the curve at the points, after all the readings. Score is the log marginal
/// likelihood.
/// </remarks>
internal sealed record OneAtATime(double[] Mean, double[,] Covariance, double Score)
{
    // every number is a whole number of steps of 2^-300, which is 5e-91
    private const int Places = 300;

    /// <summary>The noise has the variance of each reading. Leaves out the reading with the number skip.</summary>
    public static OneAtATime Fit(Kernel kernel, double[] x, double[] y, double[] noise, double[] points, int skip = -1)
    {
        // the curve at the readings and then at the points. Nothing is known yet, so the mean is 0
        double[] all = [.. x, .. points];
        var mean = new BigInteger[all.Length];
        var covariance = new BigInteger[all.Length, all.Length];
        for (var i = 0; i < all.Length; i++)
        {
            for (var j = 0; j < all.Length; j++) covariance[i, j] = ToSteps(kernel.Covariance(all[i], all[j]));
        }

        var score = 0.0;
        for (var reading = 0; reading < x.Length; reading++)
        {
            if (reading == skip) continue;

            // before it is read, y is normal with this mean, and the variance of the curve there plus that of its noise
            var surprise = ToSteps(y[reading]) - mean[reading];
            var variance = covariance[reading, reading] + ToSteps(noise[reading]);
            var squares = ToDouble(surprise * surprise / variance);
            score -= (Math.Log(2 * Math.PI * ToDouble(variance)) + squares) / 2;

            // the curve elsewhere moves by its share of the surprise, which is large where the two vary together
            // what has been read is not needed again, so go on from the next one
            BigInteger[] with = [.. Enumerable.Range(0, all.Length).Select(i => covariance[i, reading])];
            for (var i = reading + 1; i < all.Length; i++)
            {
                mean[i] += with[i] * surprise / variance;
                for (var j = reading + 1; j < all.Length; j++) covariance[i, j] -= with[i] * with[j] / variance;
            }
        }

        var atPoints = new double[points.Length, points.Length];
        for (var i = 0; i < points.Length; i++)
        {
            for (var j = 0; j < points.Length; j++)
            {
                atPoints[i, j] = ToDouble(covariance[x.Length + i, x.Length + j]);
            }
        }

        return new OneAtATime([.. mean[x.Length..].Select(ToDouble)], atPoints, score);
    }

    private static BigInteger ToSteps(double value) => new(Math.ScaleB(value, Places));
    private static double ToDouble(BigInteger steps) => Math.ScaleB((double)steps, -Places);
}
