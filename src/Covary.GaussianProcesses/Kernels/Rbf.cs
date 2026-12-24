using Covary.Numerics.Calculus;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The radial basis function kernel, also called squared exponential or Gaussian: $k = \sigma^2 e^{-r^2/2}$, where
/// $\sigma^2$ is the variance and $r$ the distance between two points in length scales. Its curves are very smooth, and
/// can be differentiated any number of times.
/// </summary>
/// <remarks>
/// Two points one length scale apart in one input, and equal in the others, have a covariance of 61% of the variance.
/// <para>
/// The time of a fit grows with the cube of the number of observations. With one input and more than about 1,000 of
/// them, <see cref="Matern52"/> is far faster. It is another model: its curves can be differentiated only twice.
/// </para>
/// </remarks>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Rbf(ReadOnlySpan<double> lengthScales, double variance)
    : StationaryKernel(lengthScales, variance)
{
    /// <summary>A kernel for one input.</summary>
    public Rbf(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    private protected override Dual Correlation(Dual squaredDistance)
    {
        // k = v * c, where c = exp(-r^2 / 2) and r is the distance in length scales: |x1 - x2| / l for one input
        return Dual.Exp(-squaredDistance / 2);
    }

    private protected override Kernel With(double[] scales, double variance) => new Rbf(scales, variance);
}
