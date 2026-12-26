using Covary.Numerics.Calculus;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 5/2$: $k = \sigma^2 (1 + \sqrt{5}\,r + \tfrac{5}{3} r^2)\,e^{-\sqrt{5}\,r}$, where
/// $\sigma^2$ is the variance and $r$ the distance between two points in length scales. Its curves have a first and
/// second derivative but no third, so they are smoother than those of Matern32 and rougher than those of Rbf.
/// </summary>
/// <remarks>
/// Two points one length scale apart in one input, and equal in the others, have a covariance of 52% of the variance.
/// </remarks>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern52(ReadOnlySpan<double> lengthScales, double variance)
    : StationaryKernel(lengthScales, variance)
{
    /// <summary>A kernel for one input.</summary>
    public Matern52(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    internal override (int Input, StateSpace Curve)? StateSpace(int inputs) =>
        InputCount == 1 ? (0, new MaternStateSpace(size: 3, LengthScales[0], Variance)) : null;

    private protected override Dual Correlation(Dual squaredDistance)
    {
        // k = v * c, where c = (1 + z + z^2 / 3) * exp(-z), z = sqrt(5) * r and r is the distance in length scales
        var z = Dual.Sqrt(5 * squaredDistance);

        return (1 + z + z * z / 3) * Dual.Exp(-z);
    }

    private protected override Kernel With(double[] scales, double variance) => new Matern52(scales, variance);
}
