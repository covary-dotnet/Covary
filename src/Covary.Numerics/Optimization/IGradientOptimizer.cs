using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// A method that searches for the minimum of a function $f$ with the help of its gradient $\nabla f$, such as Bfgs or
/// Adam.
/// </summary>
public interface IGradientOptimizer<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    /// <summary>
    /// Searches from initial for a minimum, which may be a local one. Running out of steps does not throw, so check
    /// the Reason of the result. Its Gradient is never null.
    /// </summary>
    /// <remarks>
    /// The objective may change the position it is given, and may write every gradient into the same vector. An
    /// optimiser of your own must copy both if it needs them after the call, and return vectors that nothing else will
    /// change.
    /// <para>
    /// If the objective throws a CalculationException, such as for a covariance that is singular, Bfgs and
    /// LimitedMemoryBfgs try a shorter step, and end with NoFurtherProgress if every step throws. At the start, and in
    /// the other methods, it goes on to the caller.
    /// </para>
    /// <para>
    /// Calculus.Gradient works out the gradient of a function that you write: At for a few inputs, ByReverseMode for
    /// many.
    /// </para>
    /// </remarks>
    OptimizationResult<T> Minimize(
        Func<Vector<T>, Evaluation<T>> objective,
        ReadOnlySpan<T> initial);
}
