using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels.Composition;

internal abstract class BinaryKernel(Kernel left, Kernel right) : Kernel
{
    protected Kernel Left { get; } = left ?? throw new ArgumentNullException(nameof(left));
    protected Kernel Right { get; } = right ?? throw new ArgumentNullException(nameof(right));

    // each part checks its own, and one that is null reads any number
    public sealed override int? InputCount => Left.InputCount ?? Right.InputCount;

    internal sealed override bool IsKnownSymmetric => Left.IsKnownSymmetric && Right.IsKnownSymmetric;

    public sealed override int SettingCount => Left.SettingCount + Right.SettingCount;

    public sealed override Vector<double> LogSettings =>
        Vector<double>.Concat(Left.LogSettings, Right.LogSettings);

    public sealed override Kernel WithLogSettings(ReadOnlySpan<double> logSettings)
    {
        CheckSettingCount(logSettings);

        var split = Left.SettingCount;

        return Rebuild(
            Left.WithLogSettings(logSettings[..split]),
            Right.WithLogSettings(logSettings[split..]));
    }

    internal sealed override void CheckInputCount(int count)
    {
        Left.CheckInputCount(count);
        Right.CheckInputCount(count);
    }

    protected abstract Kernel Rebuild(Kernel newLeft, Kernel newRight);
}
