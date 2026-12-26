using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests;

/// <summary>
/// The same covariances as a kernel of the caller's own. Fit knows no state for it, so it factorises the matrix.
/// </summary>
internal sealed class WithoutState(Kernel kernel) : Kernel
{
    public override int? InputCount => kernel.InputCount;
    public override int SettingCount => kernel.SettingCount;
    public override Vector<double> LogSettings => kernel.LogSettings;

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) => kernel.Covariance(x1, x2);

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) =>
        new WithoutState(kernel.WithLogSettings(logSettings));

    public override void WriteGradient(
        ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination) =>
        kernel.WriteGradient(x1, x2, destination);
}
