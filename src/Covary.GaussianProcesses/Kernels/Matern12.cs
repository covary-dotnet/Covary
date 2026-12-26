using Covary.Numerics.Calculus;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 1/2$, also called the exponential kernel or the Ornstein-Uhlenbeck process:
/// $k = \sigma^2 e^{-r}$, where $\sigma^2$ is the variance and $r$ the distance between two points in length scales.
/// Its curves are continuous but have no derivative, so they are as jagged as a random walk.
/// </summary>
/// <remarks>
/// Two points one length scale apart in one input, and equal in the others, have a covariance of 37% of the variance.
/// </remarks>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern12(ReadOnlySpan<double> lengthScales, double variance)
    : StationaryKernel(lengthScales, variance)
{
    /// <summary>A kernel for one input.</summary>
    public Matern12(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    internal override (int Input, StateSpace Curve)? StateSpace(int inputs) =>
        InputCount == 1 ? (0, new MaternStateSpace(size: 1, LengthScales[0], Variance)) : null;

    private protected override Dual Correlation(Dual squaredDistance)
    {
        // k = v * c, where c = exp(-r) and r is the distance in length scales: |x1 - x2| / l for one input
        return Dual.Exp(-Dual.Sqrt(squaredDistance));
    }

    private protected override Kernel With(double[] scales, double variance) => new Matern12(scales, variance);
}
