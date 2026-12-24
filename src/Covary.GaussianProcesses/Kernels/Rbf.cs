using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The radial basis function kernel, also called squared exponential or Gaussian: $k = \sigma^2 e^{-r^2/2}$, where
/// $\sigma^2$ is the variance and $r$ the distance between two points in length scales. Its curves are very smooth, and
/// can be differentiated any number of times.
/// </summary>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Rbf(ReadOnlySpan<double> lengthScales, double variance) : Kernel
{
    private readonly Distance _distance = new(lengthScales);

    /// <summary>A kernel for one input.</summary>
    public Rbf(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    /// <summary>
    /// One for each input, in its units. Two points this far apart in one input, and equal in the others, have a
    /// covariance of 61% of the variance.
    /// </summary>
    /// <remarks>
    /// Training moves each of them alone, and an input that does not matter gets a very long one. This is called
    /// automatic relevance determination (ARD).
    /// </remarks>
    public double[] LengthScales => _distance.LengthScales;

    /// <summary>The prior variance of the curve, in the units of $y$ squared.</summary>
    public double Variance { get; } = CheckSetting(variance, nameof(variance));

    public override int? InputCount => _distance.InputCount;
    internal override bool IsKnownSymmetric => true;
    public override int SettingCount => _distance.InputCount + 1;
    public override Vector<double> LogSettings => [.. _distance.Logs, Math.Log(Variance)];
    private protected override string WhatToDo => Distance.WhatToDo;

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckInputCount(x1, x2);

        // k = v * exp(-r^2 / 2), where r is the distance in length scales: |x1 - x2| / l for one input
        var r = _distance.Between(x1, x2);

        return Variance * Math.Exp(-r * r / 2);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Rbf(Distance.ScalesFrom(logSettings[..^1]), Math.Exp(logSettings[^1]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log l, as if all inputs shared one l, so dr/ds = -r
        // dk/dr = -r * k, so dk/ds = r^2 * k
        // let t = log v, so dk/dt = k
        var r = _distance.Between(x1, x2);
        var k = Variance * Math.Exp(-r * r / 2);
        if (k == 0)
        {
            destination.Clear();
            return;
        }

        // Distance gives each length scale its share of dk/ds
        _distance.WriteGradient(k * r * r, r, x1, x2, destination[..^1]);
        destination[^1] = k;
    }
}
