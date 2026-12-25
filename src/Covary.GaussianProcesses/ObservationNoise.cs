using System.Numerics.Tensors;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses;

/// <summary>
/// The noise of each observation at x: that of the model and its own standard error, or what rounding makes in the
/// covariances if that is more. Fit stops if rounding would decide the curve.
/// </summary>
internal sealed class ObservationNoise(GaussianProcess model, Matrix<double> x, double[]? standardErrors)
{
    /// <summary>Checks that every observation has an error above 0.</summary>
    public static void CheckStandardErrors(ReadOnlySpan<double> standardErrors, ReadOnlySpan<double> y)
    {
        if (standardErrors.Length != y.Length)
            throw new ArgumentException(
                $"y has {y.Length} values, but standardErrors has {standardErrors.Length}. Give one for each " +
                "observation", nameof(standardErrors));

        for (var i = 0; i < standardErrors.Length; i++)
        {
            CheckStandardError(standardErrors[i], nameof(standardErrors), $"[{i}]");
        }
    }

    /// <summary>Checks one error. It is often 0 by mistake, worked out from a few readings that were equal.</summary>
    public static void CheckStandardError(double error, string name, string position = "")
    {
        if (!double.IsFinite(error) || error <= 0)
            throw new ArgumentException(
                $"{name}{position} is {error}, but must be finite and above 0. Use a typical deviation of one " +
                "reading, divided by root(n) for an average of n, or for an exact one an error far below the others",
                name);
    }

    /// <summary>The variance of the noise of observation i. This is what Fit adds to the diagonal.</summary>
    public double At(int i) => Math.Max(Given(i), Rounding(i));

    /// <summary>True if rounding makes more noise at observation i than the caller gave it.</summary>
    public bool IsRounding(int i) => Rounding(i) > Given(i);

    /// <summary>The noise that rounding makes, as a share of the prior variance at the same point.</summary>
    public double RoundingShare
    {
        get
        {
            // factorising n rows of covariances is like changing each variance by about n * 2.2e-16 of itself
            // the deviation of a curve can be root(n) times smaller than the noise, like that of an average of n
            // readings, so allow for that too. This is an estimate and not a bound, so take 10 times as much
            // that also keeps the covariances away from the limit where Cholesky calls a matrix singular
            return 10 * x.Rows * Math.Sqrt(x.Rows) * 2.2e-16;
        }
    }

    /// <summary>
    /// Why Fit refuses this curve, or null if it does not. It does where rounding would decide the curve. The residuals
    /// are y minus the prior mean.
    /// </summary>
    public string? WhyRefused(Vector<double> residuals, ReadOnlySpan<double> y, Vector<double> alpha)
    {
        double[] rounding = [.. Enumerable.Range(0, x.Rows).Select(Rounding)];

        // noise with a hundredth of the variance of the residuals is a tenth of their size, so not even one digit of
        // them is certain. If they are below 1e-15 of y, every observation is at the mean, and there is nothing to lose
        var added = rounding.Select((noise, i) => Math.Max(noise - Given(i), 0)).Sum();
        var areAtTheMean = residuals.SquaredNorm <= 1e-30 * TensorPrimitives.SumOfSquares(y);
        if (added > residuals.SquaredNorm / 100 && !areAtTheMean)
            return $"Rounding makes noise with a variance of {added / x.Rows:G2} here, because the kernel gives far " +
                   "larger variances than these observations need. Use a smaller kernel variance, or for a Linear " +
                   "kernel the average of x as the center";

        // (K + noise * I) * alpha = r, and the curve is K * alpha, so it misses observation i by alpha_i * noise
        // if the model is right, miss^2 / noise is on average at most 1 for one observation, and at most n for all
        // count only the noise that rounding makes, and refuse above 25 for one, a miss of 5 deviations, or 2n + 25 for
        // all. The 2n is for many observations, and the 25 for few, where chance can more than double the sum
        double[] misses = [.. rounding.Select((noise, i) => Math.Pow(alpha[i] * noise, 2) / At(i))];
        if (misses.Max() > 25 || misses.Sum() > 2 * x.Rows + 25)
            return "The observations are so far from what the model expects that rounding would decide the curve. " +
                   "Use a larger noise variance, or if no two are at the same x, a larger kernel variance";

        return null;
    }

    private double Given(int i)
    {
        // the two are independent, so their variances add
        var error = standardErrors?[i] ?? 0;

        return model.NoiseVariance + error * error;
    }

    private double Rounding(int i) => RoundingShare * model.Kernel.Covariance(x.Row(i), x.Row(i));
}
