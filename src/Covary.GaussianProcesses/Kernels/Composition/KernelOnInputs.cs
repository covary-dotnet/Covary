using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Kernels.Composition;

/// <summary>Gives a kernel some of the inputs of each point, and ignores the others.</summary>
internal sealed class KernelOnInputs : Kernel
{
    private readonly Kernel _inner;
    private readonly Range _inputs;

    public KernelOnInputs(Kernel inner, Range inputs)
    {
        // when one end counts from the back, as in 1.., the number of inputs is only known once there are points
        var (start, end) = (inputs.Start, inputs.End);
        if (start.IsFromEnd == end.IsFromEnd && (start.IsFromEnd ? start.Value <= end.Value : start.Value >= end.Value))
            throw new ArgumentException($"{inputs} has no inputs. 1..3 is inputs 1 and 2", nameof(inputs));

        _inner = inner;
        _inputs = inputs;
    }

    public override int? InputCount => null;
    internal override bool IsKnownSymmetric => _inner.IsKnownSymmetric;
    public override int SettingCount => _inner.SettingCount;
    public override Vector<double> LogSettings => _inner.LogSettings;

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) =>
        new KernelOnInputs(_inner.WithLogSettings(logSettings), _inputs);

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        CheckHasInputs(x1, x2);

        return _inner.Covariance(x1[_inputs], x2[_inputs]);
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckHasInputs(x1, x2);

        _inner.WriteGradient(x1[_inputs], x2[_inputs], destination);
    }

    internal override (int Input, StateSpace Curve)? StateSpace(int inputs)
    {
        var (first, count) = _inputs.GetOffsetAndLength(inputs);

        return _inner.StateSpace(count) is var (input, curve) ? (first + input, curve) : null;
    }

    internal override void CheckInputCount(int count)
    {
        CheckHasInputs(count);
        _inner.CheckInputCount(_inputs.GetOffsetAndLength(count).Length);
    }

    private void CheckHasInputs(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        if (x1.Length != x2.Length)
            throw new ArgumentException(
                $"The points have {x1.Length} and {x2.Length} inputs, but need the same number");
        CheckHasInputs(x1.Length);
    }

    private void CheckHasInputs(int count)
    {
        var (start, end) = (_inputs.Start.GetOffset(count), _inputs.End.GetOffset(count));
        if (start < 0 || end > count || start >= end)
            throw new ArgumentException($"On chooses {Describe()}, counted from 0, but the points have {count} inputs");
    }

    /// <summary>Names one input as input 2, because 2..3 could be read as two of them.</summary>
    private string Describe()
    {
        var (start, end) = (_inputs.Start, _inputs.End);

        return !start.IsFromEnd && end.Equals(start.Value + 1) ? $"input {start}" : $"inputs {_inputs}";
    }
}
