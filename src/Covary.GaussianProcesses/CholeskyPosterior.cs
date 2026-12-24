using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses;

/// <summary>The posterior from the Cholesky factorisation of Ky, the covariances of the observations.</summary>
internal sealed class CholeskyPosterior(
    GaussianProcess model,
    Matrix<double> x,
    ReadOnlySpan<double> y,
    double[]? standardErrors,
    Cholesky<double> cholesky,
    Vector<double> alpha,
    double logMarginalLikelihood) : Posterior(model, x, y, standardErrors)
{
    internal override Vector<double> Alpha { get; } = alpha;
    public override double LogMarginalLikelihood { get; } = logMarginalLikelihood;

    private protected override (double Shift, double Variance) CurveAt(ReadOnlySpan<double> x)
    {
        // kStar_i = covariance between x and row i of X, for each training point
        // shift = sum_i(kStar_i * Alpha_i)
        // variance = covariance of x with itself - sum_i(v_i * v_i), where L * v = kStar

        var kStar = new Vector<double>(X.Rows);
        for (var i = 0; i < kStar.Length; i++)
        {
            kStar[i] = Model.Kernel.Covariance(x, X.Row(i));
        }

        // if a covariance is not finite, the shift is not either. Name the point before the solve refuses it
        var shift = kStar.Dot(Alpha);
        CheckPredictionIsFinite(x, "mean", shift);

        var v = cholesky.SolveLower(kStar);

        return (shift, Model.Kernel.Covariance(x, x) - v.SquaredNorm);
    }

    private protected override (Vector<double> Shift, Matrix<double> Covariance) CurveAt(Matrix<double> points)
    {
        // the same steps as for one point, with one column for each point:
        // B = K(x, points)
        // shift = B^T * Alpha
        // solve L * V = B
        // covariance = K(points, points) - V^T * V
        var kernel = Model.Kernel;
        var b = Matrix<double>.Create(
            X.Rows, points.Rows, (i, j) => kernel.Covariance(X.Row(i), points.Row(j)));
        var shift = b.Transpose() * Alpha;
        for (var i = 0; i < shift.Length; i++)
        {
            CheckPredictionIsFinite(shift[i], i);
        }

        var v = cholesky.SolveLower(b);

        // Ky = L * L^T, so V^T * V = B^T * Ky^-1 * B
        // this is the part of the prior covariance that the observations explain
        var explained = v.Transpose() * v;
        var covariance = Matrix<double>.CreateSymmetric(
            points.Rows,
            (i, j) => CheckPredictionIsFinite(
                kernel.Covariance(points.Row(i), points.Row(j)) - explained[i, j], i));

        return (shift, covariance);
    }

    private protected override Vector<double> InverseDiagonal() => cholesky.Inverse().Diagonal();

    internal override Vector<double> ScoreGradient()
    {
        // d score / d theta = 1/2 * trace((alpha * alpha^T - Ky^-1) * dKy/dtheta), where theta is the log of a setting
        // for symmetric A and B, trace(A * B) = sum_{i,j}(A_{i,j} * B_{i,j}), so every pair of observations adds
        // its weight, 1/2 * (alpha_i * alpha_j - Ky^-1_{i,j}), times the derivative of its covariance
        var inverse = cholesky.Inverse();
        var settingCount = Model.Kernel.SettingCount;
        var gradient = new Vector<double>(settingCount + 1); // +1 for noise
        var kernelGradient = new double[settingCount]; // reused for every pair

        for (var i = 0; i < X.Rows; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var weight = 0.5 * (Alpha[i] * Alpha[j] - inverse[i, j]);

                // (i, j) and (j, i) give the same derivatives, so visit one and count it twice
                if (i != j) weight *= 2;

                if (i == j)
                {
                    // noise is only on the diagonal of Ky, and d noise / d log(noise) = noise, whatever the errors are
                    // that of rounding is a share of the covariance, so it adds to the derivatives of the kernel
                    if (Noise.IsRounding(i))
                        weight *= 1 + Noise.RoundingShare;
                    else
                        gradient[^1] += weight * Model.NoiseVariance;
                }

                Model.Kernel.WriteGradient(X.Row(i), X.Row(j), kernelGradient);

                for (var s = 0; s < kernelGradient.Length; s++)
                {
                    gradient[s] += weight * kernelGradient[s];
                }
            }
        }

        return gradient;
    }
}
