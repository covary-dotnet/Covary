using Covary.Numerics.Calculus;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 3/2$: $k = \sigma^2 (1 + \sqrt{3}\,r)\,e^{-\sqrt{3}\,r}$, where $\sigma^2$ is the
/// variance and $r$ the distance between two points in length scales. Its curves have a first derivative but no second,
/// so they are rougher than those of Matern52 and Rbf.
/// </summary>
/// <remarks>
/// Two points one length scale apart in one input, and equal in the others, have a covariance of 48% of the variance.
/// </remarks>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern32(ReadOnlySpan<double> lengthScales, double variance)
    : StationaryKernel(lengthScales, variance)
{
    /// <summary>A kernel for one input.</summary>
    public Matern32(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    internal override (int Input, StateSpace Curve)? StateSpace(int inputs) =>
        InputCount == 1 ? (0, new MaternStateSpace(size: 2, LengthScales[0], Variance)) : null;

    private protected override Dual Correlation(Dual squaredDistance)
    {
        // k = v * c, where c = (1 + z) * exp(-z), z = sqrt(3) * r and r is the distance in length scales
        var z = Dual.Sqrt(3 * squaredDistance);

        return (1 + z) * Dual.Exp(-z);
    }

    private protected override Kernel With(double[] scales, double variance) => new Matern32(scales, variance);
}
