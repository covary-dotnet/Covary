namespace Covary.GaussianProcesses.Kernels.Composition;

internal sealed class SumKernel(Kernel left, Kernel right) : BinaryKernel(left, right)
{
    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        // kernels covariance simply adds
        return Left.Covariance(x1, x2) + Right.Covariance(x1, x2);
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckLength(destination);

        // params of one kernel are independent to the other.
        //other kernel contributes zero to that derivative - so just its grads of all of them
        var split = Left.SettingCount;
        Left.WriteGradient(x1, x2, destination[..split]);
        Right.WriteGradient(x1, x2, destination[split..]);
    }

    internal override (int Input, StateSpace Curve)? StateSpace(int inputs) =>
        Left.StateSpace(inputs) is var (input, left) &&
        Right.StateSpace(inputs) is var (rightInput, right) &&
        input == rightInput
            ? (input, new SumStateSpace(left, right, Left.SettingCount))
            : null;

    protected override Kernel Rebuild(Kernel newLeft, Kernel newRight) => new SumKernel(newLeft, newRight);
}
