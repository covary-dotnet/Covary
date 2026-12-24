using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The simplest optimiser: step against the gradient, $x \leftarrow x - \eta \nabla f(x)$, until it is almost 0, where
/// $\eta$ is the learning rate. Bfgs often needs fewer steps, and has no learning rate to choose.
/// </summary>
/// <remarks>
/// Converged means that the norm of the gradient, $\lVert \nabla f \rVert$, is at most the tolerance, so scale the
/// tolerance with the objective.
/// </remarks>
public sealed class GradientDescent<T> : IGradientOptimizer<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    private readonly T _learningRate;
    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <param name="learningRate">
    /// How far to step for each unit of gradient. Start with 0.1, and divide it by 10 if the search ends with
    /// NumericalFailure, or jumps from side to side until the steps run out. To settle at a minimum it must be below 2
    /// divided by the largest second derivative there. One that is 10 times too small takes about 10 times as many
    /// steps.
    /// </param>
    /// <param name="tolerance">
    /// The norm of the gradient to stop at. Start with $10^{-5}$ if the inputs and the objective are of a size near 1.
    /// A larger one stops further from the minimum, and a smaller one takes more steps.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take. Start with 10,000, as thousands are normal. Too few end with MaximumIterations.
    /// </param>
    public GradientDescent(T learningRate, T tolerance, int maxIterations)
    {
        CheckPositive(learningRate, nameof(learningRate));
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _learningRate = learningRate;
        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    public OptimizationResult<T> Minimize(Func<Vector<T>, Evaluation<T>> objective, ReadOnlySpan<T> initial)
    {
        // a small step p changes the objective by about g . p, where g is the gradient
        // for steps of one length, that is lowest straight against g: position = position - learningRate * g
        //
        // the learning rate has to suit the curvature. Take f(x) = 1/2 * c * x^2, where g = c * x and the minimum is 0:
        // x - learningRate * c * x = (1 - learningRate * c) * x
        // that is closer to 0 only if learningRate < 2 / c, so the most curved setting limits it for all of them
        var iterations = 0;
        var position = ObjectiveEvaluation.StartAt(initial);

        while (true)
        {
            var evaluation = objective.EvaluateAt(position);
            if (!evaluation.IsFinite) return Stop(TerminationReason.NumericalFailure);

            if (evaluation.Gradient.Norm <= _tolerance) return Stop(TerminationReason.Converged);

            if (iterations >= _maxIterations) return Stop(TerminationReason.MaximumIterations);

            position -= _learningRate * evaluation.Gradient;
            iterations++;

            OptimizationResult<T> Stop(TerminationReason reason) =>
                new(position, evaluation.Value, evaluation.Gradient, iterations, reason);
        }
    }
}
