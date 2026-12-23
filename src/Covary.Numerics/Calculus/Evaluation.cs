using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>
/// The value $f(x)$ and the gradient $\nabla f(x)$ of a function at one point, which an IGradientOptimizer needs at
/// each step.
/// </summary>
public readonly record struct Evaluation<T>(
    T Value,
    Vector<T> Gradient)
    where T : System.Numerics.IFloatingPointIeee754<T>;
