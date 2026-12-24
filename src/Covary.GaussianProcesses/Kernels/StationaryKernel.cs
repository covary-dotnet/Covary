using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels;

/// <summary>
/// The base of Rbf and the Matern kernels, which only depend on the distance between two points, counted in length
/// scales. Only the library can derive from it. A kernel of your own derives from Kernel.
/// </summary>
public abstract class StationaryKernel : Kernel
{
    private readonly Distance _distance;

    private protected StationaryKernel(ReadOnlySpan<double> lengthScales, double variance)
    {
        _distance = new Distance(lengthScales);
        Variance = CheckSetting(variance, nameof(variance));
    }

    /// <summary>
    /// One for each input, in its units. A shorter one lets the curve change more quickly along that input.
    /// </summary>
    /// <remarks>
    /// Training moves each of them alone, and an input that does not matter gets a very long one. This is called
    /// automatic relevance determination (ARD).
    /// </remarks>
    public double[] LengthScales => _distance.LengthScales;

    /// <summary>The prior variance of the curve, in the units of $y$ squared.</summary>
    public double Variance { get; }

    public sealed override int? InputCount => _distance.InputCount;
    internal sealed override bool IsKnownSymmetric => true;
    public sealed override int SettingCount => _distance.InputCount + 1;
    public sealed override Vector<double> LogSettings => [.. _distance.Logs, Math.Log(Variance)];
    private protected sealed override string WhatToDo => Distance.WhatToDo;

    /// <summary>
    /// The covariance as a share of the variance, so it is 1 at a distance of 0. The gradient follows from it, as Dual
    /// carries the derivative along.
    /// </summary>
    private protected abstract Dual Correlation(Dual squaredDistance);

    private protected abstract Kernel With(double[] scales, double variance);

    public sealed override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        return With(Distance.ScalesFrom(logSettings[..^1]), Math.Exp(logSettings[^1]));
    }

    public sealed override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckInputCount(x1, x2);

        // beyond 1,000 length scales exp(-r) rounds to 0. Much further out, a Matern would be infinity * 0
        var squared = _distance.Squared(x1, x2);
        if (squared > 1e6) return 0;

        return Variance * Correlation(squared).Value;
    }

    public sealed override void WriteGradient(
        ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckInputCount(x1, x2);
        CheckLength(destination);

        var squared = _distance.Squared(x1, x2);
        if (squared > 1e6)
        {
            destination.Clear();
            return;
        }

        // k = v * c. new Dual(r^2, 1) says that r^2 is what changes, so Dual gives dc/d(r^2) beside c
        // for Rbf, c = exp(-r^2 / 2) and dc/d(r^2) = -c / 2. Distance goes on from r^2 to each length scale
        // let t = log v, so dk/dt = k
        var c = Correlation(new Dual(squared, 1));
        destination[^1] = Variance * c.Value;

        // two equal points stay equal whatever the length scales are. But a root is infinitely steep at 0, so for a
        // Matern Dual gives infinity or NaN there
        if (squared == 0)
            destination[..^1].Clear();
        else
            _distance.WriteGradient(Variance * c.Derivative, x1, x2, destination[..^1]);
    }
}
