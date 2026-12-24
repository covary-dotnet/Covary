using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// For a straight line $a + b(x - c)$, where neither the intercept $a$ nor the slope $b$ is known:
/// $k(x, x') = \sigma_a^2 + \sigma_b^2 (x - c)(x' - c)$. Add it to another kernel for a curve with a trend, which then
/// continues beyond the observations.
/// </summary>
/// <remarks>
/// Take the average of $x$ as the center $c$. With years and a center of 0, the intercept is the value in the year 0.
/// Linear alone is then sure of a trend that is far too flat, even after training, and beside another kernel training
/// can drop it.
/// <para>
/// To train, take the average from $y$ or pass a ConstantMean, and start the slope variance $\sigma_b^2$ at the
/// variance of $y$ over that of $x$, and the intercept variance $\sigma_a^2$ at that of $y$. Alone, two exact
/// observations decide the line, so more than two need noise, unless they lie on it. A product of two gives quadratic
/// curves.
/// </para>
/// </remarks>
/// <param name="slopeVariance">The prior variance $\sigma_b^2$ of the slope.</param>
/// <param name="interceptVariance">The prior variance $\sigma_a^2$ of the intercept.</param>
/// <param name="center">The $x$ where the line has the value of its intercept, $c$.</param>
public sealed class Linear(double slopeVariance, double interceptVariance, double center) : Kernel
{
    /// <summary>
    /// In the units of $y$ squared over $x$ squared. Its square root is the typical size of the slope.
    /// </summary>
    public double SlopeVariance { get; } = CheckSetting(slopeVariance, nameof(slopeVariance));

    /// <summary>
    /// In the units of $y$ squared. Its square root is the typical size of the value at the center $c$.
    /// </summary>
    public double InterceptVariance { get; } = CheckSetting(interceptVariance, nameof(interceptVariance));

    /// <summary>
    /// The $c$ of the formula, where the line has its intercept. Training does not change it. If it is far from the
    /// observations, rounding can make the deviations of a prediction wider than they need to be.
    /// </summary>
    public double Center { get; } = double.IsFinite(center)
        ? center
        : throw new ArgumentOutOfRangeException(nameof(center), center, "center must be finite");

    internal override bool IsKnownSymmetric => true;
    public override int SettingCount => 2;
    public override Vector<double> LogSettings => [Math.Log(SlopeVariance), Math.Log(InterceptVariance)];

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckInputCount(x1, x2);

        // f(x) = a + b * u, where u = x - center, and a and b are independent with means of 0, so E[a * b] = 0
        // k = E[f(x1) * f(x2)] = E[a^2] + u1 * u2 * E[b^2]
        // the prior variance is E[a^2] + u^2 * E[b^2], so unlike the other kernels it depends on where x is
        return InterceptVariance + SlopeVariance * (x1[0] - Center) * (x2[0] - Center);
    }

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return new Linear(Math.Exp(logSettings[0]), Math.Exp(logSettings[1]), Center);
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        // let s = log of the slope variance, so dk/ds = u1 * u2 * exp(s), the whole term of the slope
        // let t = log of the intercept variance, so dk/dt = exp(t), the other term
        destination[0] = SlopeVariance * (x1[0] - Center) * (x2[0] - Center);
        destination[1] = InterceptVariance;
    }
}
