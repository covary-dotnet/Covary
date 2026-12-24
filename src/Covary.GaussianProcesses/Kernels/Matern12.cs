using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The Matern kernel with $\nu = 1/2$, also called the exponential kernel or the Ornstein-Uhlenbeck process:
/// $k = \sigma^2 e^{-r}$, where $\sigma^2$ is the variance and $r$ the distance between two points in length scales.
/// Its curves are continuous but have no derivative, so they are as jagged as a random walk.
/// </summary>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Matern12(ReadOnlySpan<double> lengthScales, double variance) : Kernel
{
    private readonly Distance _distance = new(lengthScales);

    /// <summary>A kernel for one input.</summary>
    public Matern12(double lengthScale, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], variance)
    {
    }

    /// <summary>
    /// One for each input, in its units. Two points this far apart in one input, and equal in the others, have a
    /// covariance of 37% of the variance.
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

        // k = v * exp(-z), where z is the distance in length scales: |x1 - x2| / l for one input
        return Variance * Math.Exp(-_distance.Between(x1, x2));
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Matern12(Distance.ScalesFrom(logSettings[..^1]), Math.Exp(logSettings[^1]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log l, as if all inputs shared one l, so dz/ds = -z
        // dk/dz = -k, so dk/ds = z * k
        // let t = log v, so dk/dt = k
        var z = _distance.Between(x1, x2);
        var k = Variance * Math.Exp(-z);
        if (k == 0)
        {
            destination.Clear();
            return;
        }

        // Distance gives each length scale its share of dk/ds
        _distance.WriteGradient(z * k, z, x1, x2, destination[..^1]);
        destination[^1] = k;
    }
}
