namespace Covary.GaussianProcesses;

/// <summary>
/// A prior mean that is the same everywhere, $m(x) = c$, for a curve that varies around a known level.
/// </summary>
/// <param name="constant">The value $c$, in the units of $y$.</param>
public sealed class ConstantMean(double constant) : IMeanFunction
{
    public int? InputCount => null;

    public double At(ReadOnlySpan<double> x) => constant;
}
