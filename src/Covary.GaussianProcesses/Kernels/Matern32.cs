using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 3/2$: $k = \sigma^2 (1 + \sqrt{3}\,r)\,e^{-\sqrt{3}\,r}$, where $\sigma^2$ is the
/// variance and $r$ the distance between two points in length scales. Its curves have a first derivative but no second,
/// so they are rougher than those of Matern52 and Rbf.
/// </summary>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern32(ReadOnlySpan<double> lengthScales, double variance) : Kernel
{
    private readonly Distance _distance = new(lengthScales);

    /// <summary>A kernel for one input.</summary>
    public Matern32(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    /// <summary>
    /// One for each input, in its units. Two points this far apart in one input, and equal in the others, have a
    /// covariance of 48% of the variance.
    /// </summary>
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

        // k = v * (1 + z) * exp(-z), where z = sqrt(3) * r and r is the distance in length scales
        var z = Math.Sqrt(3) * _distance.Between(x1, x2);
        var scale = Variance * Math.Exp(-z);
        if (scale == 0) return 0;

        return scale * (1 + z);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Matern32(Distance.ScalesFrom(logSettings[..^1]), Math.Exp(logSettings[^1]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log l, as if all inputs shared one l, so dz/ds = -z
        // dk/dz = -v * z * exp(-z), so dk/ds = -z * dk/dz
        // let t = log v, so dk/dt = k
        var r = _distance.Between(x1, x2);
        var z = Math.Sqrt(3) * r;
        var scale = Variance * Math.Exp(-z);
        if (scale == 0)
        {
            destination.Clear();
            return;
        }

        // Distance gives each length scale its share of dk/ds
        _distance.WriteGradient(scale * z * z, r, x1, x2, destination[..^1]);
        destination[^1] = scale * (1 + z);
    }
}
