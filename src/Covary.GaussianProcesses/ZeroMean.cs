namespace Covary.GaussianProcesses;

/// <summary>
/// The mean $m(x) = 0$, which a GaussianProcess uses if it is not given one. Far from the observations, predictions can
/// return to 0, so use another mean if $y$ is not centred on 0.
/// </summary>
public sealed class ZeroMean : IMeanFunction
{
    public int? InputCount => null;

    public double At(ReadOnlySpan<double> x) => 0;
}
