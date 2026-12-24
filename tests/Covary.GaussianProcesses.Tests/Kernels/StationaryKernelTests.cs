using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class StationaryKernelTests
{
    /// <summary>Each kernel with its derivative for the log of the length scale, worked out by hand.</summary>
    public static TheoryData<StationaryKernel, Func<double, double>> Derivatives => new()
    {
        // let s = log l, so dr/ds = -r, and dk/ds = -r * dk/dr
        { new Rbf(1, 1), r => r * r * Math.Exp(-r * r / 2) },
        { new Matern12(1, 1), r => r * Math.Exp(-r) },
        // for z = root(3) * r, dk/dz = -z * exp(-z)
        { new Matern32(1, 1), r => 3 * r * r * Math.Exp(-Math.Sqrt(3) * r) },
        // for z = root(5) * r, dk/dz = -z * (1 + z) * exp(-z) / 3
        { new Matern52(1, 1), r => 5 * r * r * (1 + Math.Sqrt(5) * r) * Math.Exp(-Math.Sqrt(5) * r) / 3 }
    };

    [Theory]
    [MemberData(nameof(Derivatives))]
    public void Gradient_WhenDistanceGoesFromTinyToLarge_MatchesDerivativeByHand(
        StationaryKernel kernel, Func<double, double> derivative)
    {
        foreach (var r in new[] { 1e-150, 1e-9, 1e-4, 0.1, 1, 3, 40, 1e3 })
        {
            Assert.Equal(derivative(r), kernel.Gradient(0, r)[0], tolerance: 1e-15);
        }
    }

    [Fact]
    public void Gradient_WhenPointsDifferInOneInput_IsZeroForTheOther()
    {
        // exp(-r) with r = 2 has the derivative r * exp(-r) for its own length scale
        var gradient = new Matern12([1, 1], variance: 1).Gradient([0, 5], [2, 5]);

        Assert.Equal(2 * Math.Exp(-2), gradient[0], precision: 14);
        Assert.Equal(0, gradient[1]);
    }
}
