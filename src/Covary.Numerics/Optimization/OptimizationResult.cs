using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>Where an optimiser stopped, and why.</summary>
/// <param name="Position">The position where it stopped.</param>
/// <param name="Value">The objective at Position.</param>
/// <param name="Gradient">The gradient at Position, or null if the method does not use one.</param>
/// <param name="Iterations">Steps, not evaluations. A step of Bfgs or LimitedMemoryBfgs may take several.</param>
/// <param name="Reason">Why it stopped. Check this before trusting Position.</param>
public sealed record OptimizationResult<T>(
    Vector<T> Position,
    T Value,
    Vector<T>? Gradient,
    int Iterations,
    TerminationReason Reason)
    where T : System.Numerics.IFloatingPointIeee754<T>;

/// <summary>Why an optimiser stopped, so that a run that failed is not taken for a minimum.</summary>
/// <remarks>
/// A function that falls without end has no minimum. The search then usually ends with MaximumIterations,
/// NumericalFailure or NoFurtherProgress, so if Position or Value is far larger than you expect, look for a missing
/// limit or a wrong sign. It can even be Converged where the gradient is close to 0: $x^3$ is flat at 0, and $-\log x$
/// gets ever flatter.
/// </remarks>
public enum TerminationReason
{
    /// <summary>
    /// The position passed the method's own test for a minimum, which each method describes. The test can be fooled:
    /// the gradient is also 0 at the top of a hill.
    /// </summary>
    Converged,

    /// <summary>It took as many steps as it was allowed, and had not converged.</summary>
    MaximumIterations,

    /// <summary>The value or the norm of the gradient is NaN or infinite at this position.</summary>
    NumericalFailure,

    /// <summary>
    /// The method found no step that improves the position enough. This can happen right beside a minimum, so the
    /// position may still be good. A small gradient is a sign of that.
    /// </summary>
    NoFurtherProgress
}
