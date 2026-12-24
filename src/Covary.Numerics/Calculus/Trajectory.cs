namespace Covary.Numerics.Calculus;

/// <summary>
/// The solution $y(t)$ of a differential equation: <c>Values[i]</c> is $y$ at <c>Times[i]</c>, and At gives $y$ in
/// between.
/// </summary>
/// <typeparam name="T">A double if $y$ is one value, or a Vector of them if it is several.</typeparam>
public sealed class Trajectory<T>
{
    private readonly double[] _times;

    // gives y at a time from Times[i] to the next, usually with one step of the method
    private readonly Func<int, double, T> _stepFrom;

    internal Trajectory(double[] times, T[] values, Func<int, double, T> stepFrom)
    {
        _times = times;
        Times = times[..]; // a copy, because the caller may change it
        Values = values; // At does not read these, so they need no copy
        _stepFrom = stepFrom;
    }

    /// <summary>The times $t$ of the solution, in the order that the solver reached them.</summary>
    public double[] Times { get; }

    /// <summary>
    /// $y$ at each of Times. The highest of them can be too low, because $y$ can be higher in between.
    /// </summary>
    public T[] Values { get; }

    /// <summary>
    /// $y$ at any time from the first to the last. Each call costs about two steps, because it runs slope again.
    /// </summary>
    /// <remarks>
    /// It takes one step from the last of Times before this one, shorter than the step that was taken there, so it is
    /// about as accurate as Values. A variable that slope uses must still have the value it had. In several threads
    /// slope runs in all of them at once, so it must not reuse an array.
    /// <para>
    /// After SolveBoundaryValues it reads a cubic instead, which is quick, does not run slope, and meets the tolerance.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Repeating a step no longer ends where it did.</exception>
    /// <exception cref="CalculationException">slope has no value at a point that this step uses.</exception>
    public T At(double time)
    {
        var isForwards = _times[0] <= _times[^1];
        var (first, last) = isForwards ? (_times[0], _times[^1]) : (_times[^1], _times[0]);
        if (!(time >= first && time <= last))
            throw new ArgumentOutOfRangeException(nameof(time), time, $"time must be from {first} to {last}");

        var before = Array.FindLastIndex(_times, t => isForwards ? t <= time : t >= time);

        return _stepFrom(before, time);
    }
}
