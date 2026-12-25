using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>A lowest and a highest value for each input of an objective. Either can be infinite.</summary>
internal sealed class Limits<T>(ReadOnlySpan<T> lower, ReadOnlySpan<T> upper)
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    // copies, because the objective may change the vectors of the caller during the search
    private readonly Vector<T> _lower = Vector<T>.From(lower);
    private readonly Vector<T> _upper = Vector<T>.From(upper);

    public static Limits<T> None(int inputs) => new(NoLower(inputs), NoUpper(inputs));

    public static Vector<T> NoLower(int inputs) => Vector<T>.Create(inputs, _ => T.NegativeInfinity);

    public static Vector<T> NoUpper(int inputs) => Vector<T>.Create(inputs, _ => T.PositiveInfinity);

    /// <summary>
    /// The two positions a step to each side in one input, or on a limit if that is closer. The step is for an input of
    /// a size near 1. A larger one, or one with limits close together, gets a step to match. If rounding hides that
    /// step, they are the two limits.
    /// </summary>
    public (Vector<T> Below, Vector<T> Above) Around(Vector<T> position, int input, T step)
    {
        step *= T.Min(T.Max(T.One, T.Abs(position[input])), _upper[input] - _lower[input]);

        var (below, above) = (position[..], position[..]);
        below[input] -= step;
        above[input] += step;

        (below, above) = (Clamp(below), Clamp(above));

        // from 1 to 1 + 1e-14 there are only 45 doubles, and a small share of that is less than the gap to the next one
        if (below[input] == above[input]) (below[input], above[input]) = (_lower[input], _upper[input]);

        return (below, above);
    }

    public bool IsOnLimit(Vector<T> position, int input) =>
        position[input] == _lower[input] || position[input] == _upper[input];

    /// <summary>The closest position within the limits. An input beyond a limit moves exactly onto it.</summary>
    public Vector<T> Clamp(Vector<T> position)
    {
        var result = new Vector<T>(position.Length);
        Entries.Clamp(position.AsSpan(), _lower.AsSpan(), _upper.AsSpan(), result.AsWritableSpan());
        return result;
    }

    /// <summary>
    /// The position with every input that is beyond a limit as far inside it as it was outside. From 0 to 1, that takes
    /// -0.2 to 0.2, and 1.3 to 0.7.
    /// </summary>
    public Vector<T> Reflect(Vector<T> position) => Clamp(Vector<T>.Create(position.Length, i =>
    {
        // more than a whole box outside would come out beyond the other limit, and Clamp puts it there
        var nearest = T.Clamp(position[i], _lower[i], _upper[i]);
        return nearest + (nearest - position[i]);
    }));

    /// <summary>
    /// 1 for an input that is free to move, and 0 for one that is held: it is on a limit, and the objective only gets
    /// lower beyond it.
    /// </summary>
    public Vector<T> FreeInputs(Vector<T> position, Vector<T> gradient) => Vector<T>.Create(position.Length, i =>
    {
        // the objective gets lower against the gradient
        var isHeld = (position[i] == _lower[i] && gradient[i] > T.Zero)
                     || (position[i] == _upper[i] && gradient[i] < T.Zero);

        return isHeld ? T.Zero : T.One;
    });
}
