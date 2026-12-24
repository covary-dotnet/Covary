using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The rational quadratic kernel, a mixture of Rbf kernels with different length scales:
/// $k = \sigma^2 (1 + r^2 / 2\alpha)^{-\alpha}$, where $\sigma^2$ is the variance and $r$ the distance between two
/// points in length scales. It suits a curve with both slow and quick changes.
/// </summary>
/// <remarks>
/// The time of a fit grows with the cube of the number of observations. With one input and more than about 1,000 of
/// them, <see cref="Matern52"/> is far faster, but it is another model, with one length scale.
/// </remarks>
/// <param name="lengthScales">One length scale for each input, in its units.</param>
/// <param name="alpha">The $\alpha$ of the formula. A small one mixes many length scales.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class RationalQuadratic(ReadOnlySpan<double> lengthScales, double alpha, double variance) : Kernel
{
    private readonly Distance _distance = new(lengthScales);

    /// <summary>A kernel for one input.</summary>
    public RationalQuadratic(double lengthScale, double alpha, double variance)
        : this([CheckSetting(lengthScale, nameof(lengthScale))], alpha, variance)
    {
    }

    /// <summary>
    /// One for each input, in its units. Two points this far apart in one input, and equal in the others, have a
    /// covariance of 61% of the variance when $\alpha$ is large, and more when it is small.
    /// </summary>
    public double[] LengthScales => _distance.LengthScales;

    /// <summary>Has no units. A small one mixes many length scales, and a very large one gives almost an Rbf.</summary>
    public double Alpha { get; } = CheckSetting(alpha, nameof(alpha));

    /// <summary>The prior variance of the curve, in the units of $y$ squared.</summary>
    public double Variance { get; } = CheckSetting(variance, nameof(variance));

    public override int? InputCount => _distance.InputCount;
    internal override bool IsKnownSymmetric => true;
    public override int SettingCount => _distance.InputCount + 2;
    public override Vector<double> LogSettings => [.. _distance.Logs, Math.Log(Alpha), Math.Log(Variance)];
    private protected override string WhatToDo => Distance.WhatToDo;

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckInputCount(x1, x2);

        // k = v * (1 + z)^(-a), where z = r^2 / (2 * a) and r is the distance in length scales
        return Covariance(_distance.Squared(x1, x2) / 2 / Alpha);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new RationalQuadratic(
            Distance.ScalesFrom(logSettings[..^2]), Math.Exp(logSettings[^2]), Math.Exp(logSettings[^1]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // dk/dz = -a * k / (1 + z), and z = r^2 / (2 * a), so dk/d(r^2) = -k / (2 * (1 + z))
        // let q = log a, so dz/dq = -z
        // log k = log v - a * log(1 + z), so dk/dq = a * k * (w - log(1 + z)), where w = z / (1 + z)
        // let t = log v, so dk/dt = k
        var z = _distance.Squared(x1, x2) / 2 / Alpha;
        var k = Covariance(z);
        if (k == 0)
        {
            destination.Clear();
            return;
        }

        _distance.WriteGradient(-k / 2 / (1 + z), x1, x2, destination[..^2]);
        destination[^2] = k * LogAlphaDerivative(z);
        destination[^1] = k;
    }

    // (1 + z)^(-a) = exp(-a * log(1 + z)). Math.Pow would see 1 + z after rounding, and a large alpha magnifies that
    private double Covariance(double z) => Variance * Math.Exp(-Alpha * LogOnePlus(z));

    /// <summary>
    /// The derivative of log k with respect to log alpha: alpha * (w - log(1 + z)), where w = z / (1 + z).
    /// </summary>
    private double LogAlphaDerivative(double z)
    {
        var w = z / (1 + z);

        // when alpha is large, w and log(1 + z) are almost equal, and subtracting them loses most of the digits
        // 1 + z = 1 / (1 - w), so log(1 + z) = -log(1 - w) = w + w^2/2 + w^3/3 + ...
        // the first w cancels exactly, leaving -(w^2/2 + w^3/3 + ...). Below 1e-3, four terms are enough
        // for an alpha of 1e170, w^2 is too small for a double, so multiply w by alpha first
        if (w < 1e-3)
            return -(Alpha * w) * w * (1.0 / 2 + w * (1.0 / 3 + w * (1.0 / 4 + w / 5)));

        return Alpha * (w - LogOnePlus(z));
    }

    /// <summary>Calculates log(1 + z), keeping its digits when z is small.</summary>
    private static double LogOnePlus(double z)
    {
        // u is 1 + z after rounding, so u - 1 is the part of z that was kept
        // log(u) / (u - 1) barely changes with that rounding, so multiplying it by the real z corrects the answer
        // if z was lost completely, log(1 + z) = z to every digit. Infinity stays infinity
        var u = 1 + z;
        if (u == 1 || double.IsInfinity(u)) return z;

        return Math.Log(u) * (z / (u - 1));
    }
}
