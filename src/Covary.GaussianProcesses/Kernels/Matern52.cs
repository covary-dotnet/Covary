using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 5/2$: $k = \sigma^2 (1 + \sqrt{5}\,r + \tfrac{5}{3} r^2)\,e^{-\sqrt{5}\,r}$, where
/// $\sigma^2$ is the variance and $r$ the distance between two points in length scales. Its curves have a first and
/// second derivative but no third, so they are smoother than those of Matern32 and rougher than those of Rbf.
/// </summary>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern52(ReadOnlySpan<double> lengthScales, double variance) : Kernel
{
    private readonly Distance _distance = new(lengthScales);

    /// <summary>A kernel for one input.</summary>
    public Matern52(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    /// <summary>
    /// One for each input, in its units. Two points this far apart in one input, and equal in the others, have a
    /// covariance of 52% of the variance.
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

        // k = v * (1 + z + z * z / 3) * exp(-z), where z = sqrt(5) * r and r is the distance in length scales
        var z = Math.Sqrt(5) * _distance.Between(x1, x2);
        var scale = Variance * Math.Exp(-z);
        if (scale == 0) return 0;

        return scale * (1 + z + z * z / 3);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Matern52(Distance.ScalesFrom(logSettings[..^1]), Math.Exp(logSettings[^1]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log l, as if all inputs shared one l, so dz/ds = -z
        // dk/dz = -v * z * (1 + z) * exp(-z) / 3, so dk/ds = -z * dk/dz
        // let t = log v, so dk/dt = k
        var r = _distance.Between(x1, x2);
        var z = Math.Sqrt(5) * r;
        var scale = Variance * Math.Exp(-z);
        if (scale == 0)
        {
            destination.Clear();
            return;
        }

        // Distance gives each length scale its share of dk/ds
        _distance.WriteGradient(scale * z * z * (1 + z) / 3, r, x1, x2, destination[..^1]);
        destination[^1] = scale * (1 + z + z * z / 3);
    }
}
