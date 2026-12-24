using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The periodic kernel, also called exp-sine-squared: $k = \sigma^2 \exp(-2 \sin^2(\pi (x - x') / p) / \ell^2)$, for a
/// period $p$, a length scale $\ell$ and a variance $\sigma^2$. Its curves repeat exactly after every period.
/// </summary>
/// <param name="lengthScale">The length scale $\ell$. A smaller one allows more variation within each period.</param>
/// <param name="period">The period $p$, in the units of $x$.</param>
/// <param name="variance">The prior variance of the curve, in the units of $y$ squared.</param>
public sealed class Periodic(double lengthScale, double period, double variance) : Kernel
{
    /// <summary>Has no units, as it divides a sine. A smaller one allows more variation within each period.</summary>
    public double LengthScale { get; } = CheckSetting(lengthScale, nameof(lengthScale));

    /// <summary>In the units of $x$. The curves repeat after this distance.</summary>
    public double Period { get; } = CheckSetting(period, nameof(period));

    /// <summary>The prior variance of the curve, in the units of $y$ squared.</summary>
    public double Variance { get; } = CheckSetting(variance, nameof(variance));

    internal override bool IsKnownSymmetric => true;
    public override int SettingCount => 3;
    public override Vector<double> LogSettings => [Math.Log(LengthScale), Math.Log(Period), Math.Log(Variance)];

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckInputCount(x1, x2);

        // k = v * exp(-2 * z^2), where z = sin(a) / l and a = pi * (x1 - x2) / p
        var z = Math.Sin(AngleWithinPeriod(x1[0], x2[0])) / LengthScale;

        return Variance * Math.Exp(-2 * z * z);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Periodic(Math.Exp(logSettings[0]), Math.Exp(logSettings[1]), Math.Exp(logSettings[2]));
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log l, so dz/ds = -z
        // dk/dz = -4 * z * k, so dk/ds = 4 * z^2 * k
        // let q = log p, so da/dq = -a and dz/dq = -a * cos(a) / l
        // so dk/dq = 4 * z * k * a * cos(a) / l
        // let t = log v, so dk/dt = k
        var angle = AngleWithinPeriod(x1[0], x2[0]);
        var z = Math.Sin(angle) / LengthScale;
        var k = Variance * Math.Exp(-2 * z * z);
        if (k == 0)
        {
            destination.Clear();
            return;
        }

        // z * cos(a) repeats every period, but the a that multiplies it does not
        var a = Math.PI * ((x1[0] - x2[0]) / Period);

        destination[0] = 4 * z * z * k;
        destination[1] = 4 * z * k * a * Math.Cos(angle) / LengthScale;
        destination[2] = k;
    }

    private double AngleWithinPeriod(double x1, double x2)
    {
        // a whole period adds pi to a, which flips the signs of sin(a) and cos(a). They cancel in z^2 and z * cos(a),
        // so whole periods can be left out. Keeping them adds rounding errors, 1e-12 or more after 10,000 periods,
        // which differ for every pair of points, and the covariance matrix may then not be positive semidefinite
        // x1 % p is exact but x1 - x2 is rounded, so take the remainders first
        var position1 = x1 % Period;
        var position2 = x2 % Period;

        return Math.PI * ((position1 - position2) / Period);
    }
}
