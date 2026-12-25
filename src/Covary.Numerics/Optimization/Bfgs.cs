using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The BFGS method, named after Broyden, Fletcher, Goldfarb and Shanno. It estimates the curvature of the objective
/// from successive gradients, and often needs fewer steps than gradient descent.
/// </summary>
/// <remarks>
/// Converged means that the norm of the gradient, $\lVert \nabla f \rVert$, is at most the tolerance, so scale the
/// tolerance with the objective. If the objective throws a CalculationException at every length of a step, the search
/// ends with NoFurtherProgress, and the message is lost.
/// <para>
/// For more than about 100 unknowns, LimitedMemoryBfgs usually needs fewer evaluations and less time. It can also keep
/// each input within limits, for a few inputs too.
/// </para>
/// </remarks>
public sealed class Bfgs<T> : IGradientOptimizer<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <param name="tolerance">
    /// The norm of the gradient to stop at. Start with $10^{-5}$ if the inputs and the objective are of a size near 1.
    /// A larger one stops further from the minimum. One below about $10^{-8}$ can be lost in the rounding of the
    /// objective, and the search then ends beside the minimum with NoFurtherProgress.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take. It is only a guard, so start with 1000. A few inputs often take 10 to 50 steps, and a
    /// hard objective with 100 inputs about 500. Too few end with MaximumIterations.
    /// </param>
    public Bfgs(T tolerance, int maxIterations)
    {
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    public OptimizationResult<T> Minimize(Func<Vector<T>, Evaluation<T>> objective, ReadOnlySpan<T> initial)
    {
        // near the current position, the objective f is close to a quadratic in the step p:
        // f(position + p) = f + g . p + 1/2 * p . (B * p), where g is the gradient and B is the Hessian (the curvature)
        // its gradient is g + B * p, which is 0 at the Newton step p = -B^-1 * g
        //
        // B needs second derivatives, but the change in g over each step shows a little more of it
        // so build up H, an approximation of B^-1. With the inverse, a step is a multiplication, with nothing to solve
        var iterations = 0;
        var position = ObjectiveEvaluation.StartAt(initial);

        var evaluation = objective.EvaluateAt(position);
        if (!evaluation.IsFinite) return Stop(TerminationReason.NumericalFailure);

        var limits = Limits<T>.None(position.Length);
        var inverseHessian = Matrix<T>.Identity(position.Length);
        var updates = 0;
        var longestStep = T.One;

        while (true)
        {
            if (evaluation.Gradient.Norm <= _tolerance) return Stop(TerminationReason.Converged);

            if (iterations >= _maxIterations) return Stop(TerminationReason.MaximumIterations);

            // p = -H * g
            var direction = -(inverseHessian * evaluation.Gradient);

            // H starts as I, and stays so in a direction that no step has taken yet. There p is as long as the slope is
            // steep, which says nothing about how far away the minimum is
            // it takes a step for each input to see every direction. Until then go no further than the longest step so
            // far, or 1 at first. The search doubles it while the slope is still steep
            if (updates < position.Length) direction *= T.Min(T.One, longestStep / direction.Norm);

            if (QuasiNewton.Search(objective, position, evaluation, direction, limits) is not { } next)
                return Stop(TerminationReason.NoFurtherProgress);

            var s = next.Position - position;
            var y = next.Evaluation.Gradient - evaluation.Gradient;
            if (QuasiNewton.ShowsCurvature(s, y))
            {
                inverseHessian = Update(inverseHessian, s, y);
                updates++;
            }

            longestStep = T.Max(longestStep, s.Norm);
            (position, evaluation) = next;
            iterations++;
        }

        OptimizationResult<T> Stop(TerminationReason reason) =>
            new(position, evaluation.Value, evaluation.Gradient, iterations, reason);
    }

    /// <summary>Corrects H using a step s, and the change in gradient y that it caused.</summary>
    private static Matrix<T> Update(Matrix<T> inverseHessian, Vector<T> s, Vector<T> y)
    {
        // B * s = y on a quadratic, so the new H has to satisfy H * y = s (the secant equation)
        // a positive definite H then needs s . y = y . (H * y) > 0, meaning that the slope along s went up
        // near the top of a hill it goes down. The caller keeps the old H there, or the next step could go uphill
        //
        // with rho = 1 / (s . y), the update is
        // H_new = (I - rho * s * y^T) * H * (I - rho * y * s^T) + rho * s * s^T
        //
        // H_new * y = s, because the last bracket gives y - rho * y * (s . y) = 0, and rho * s * (s . y) = s is left
        var rho = T.One / s.Dot(y);

        // those matrix products take about n^3 operations, so multiply out one bracket at a time, which takes n^2
        // multiplying out both at once leaves large terms that cancel, and their rounding can spoil H
        // left = (I - rho * s * y^T) * H = H - rho * s * (H * y)^T, because H is symmetric
        // H_new = left * (I - rho * y * s^T) + rho * s * s^T = left + rho * (s - left * y) * s^T
        var left = inverseHessian - rho * s.OuterProduct(inverseHessian * y);

        return left + rho * (s - left * y).OuterProduct(s);
    }
}
