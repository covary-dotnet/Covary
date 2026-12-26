using static Covary.GaussianProcesses.StateMatrix;

namespace Covary.GaussianProcesses;

/// <summary>The sum of two independent curves along the same x, whose state holds the states of both.</summary>
internal sealed class SumStateSpace : StateSpace
{
    // let h = f + g. The two are independent, so F and Q of the state (f, f', g, g') have a block for each, and zeros
    // beside them. An observation sees h, so keep h in place of f: the state is (h, f', g, g') = T * (f, f', g, g')
    // a step is then T * F * T^-1, and its noise T * Q * T^T
    //
    // two Matern12 of which a step leaves 0.5 and 0.8: h goes to 0.5 * f + 0.8 * g = 0.5 * h + 0.3 * g, and so
    // T = [1, 1; 0, 1] and T^-1 = [1, -1; 0, 1], and T * [0.5, 0; 0, 0.8] * T^-1 = [0.5, 0.3; 0, 0.8]
    private readonly StateSpace _left;
    private readonly StateSpace _right;
    private readonly int _leftSettings;
    private readonly StateMatrix _t;
    private readonly StateMatrix _inverse;

    public SumStateSpace(StateSpace left, StateSpace right, int leftSettings)
    {
        _left = left;
        _right = right;
        _leftSettings = leftSettings;
        Size = left.Size + right.Size;
        _t = Identity(Size);
        _inverse = Identity(Size);
        (_t[0, left.Size], _inverse[0, left.Size]) = (1, -1);
        Prior = _t * Blocks(left.Prior, right.Prior) * _t.Transpose();
    }

    public override int Size { get; }
    public override StateMatrix Prior { get; }

    public override (StateMatrix F, StateMatrix Q) Step(double dx)
    {
        var (leftF, leftQ) = _left.Step(dx);
        var (rightF, rightQ) = _right.Step(dx);

        return (_t * Blocks(leftF, rightF) * _inverse, _t * Blocks(leftQ, rightQ) * _t.Transpose());
    }

    public override void AddGradient(
        double dx, in StateMatrix q, in StateMatrix byF, in StateMatrix byQ, Span<double> gradient)
    {
        // sum(A * (T * B * T^-1)) = sum((T^T * A * T^-T) * B), so go back to (f, f', g, g'), and give each kernel its
        // own blocks
        var ownQ = _inverse * q * _inverse.Transpose();
        var byOwnF = _t.Transpose() * byF * _inverse.Transpose();
        var byOwnQ = _t.Transpose() * byQ * _t;

        var (left, right) = (_left.Size, _right.Size);
        _left.AddGradient(
            dx, ownQ.Block(0, left), byOwnF.Block(0, left), byOwnQ.Block(0, left), gradient[.._leftSettings]);
        _right.AddGradient(
            dx, ownQ.Block(left, right), byOwnF.Block(left, right), byOwnQ.Block(left, right),
            gradient[_leftSettings..]);
    }
}
