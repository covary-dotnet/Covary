using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The Adam method, short for adaptive moment estimation: gradient descent with momentum, and a step size of its own
/// for each setting. The first step moves a setting by about the learning rate, unless its gradient is close to 0.
/// </summary>
/// <remarks>
/// Converged means that the norm of the gradient, $\lVert \nabla f \rVert$, is at most the tolerance, so scale the
/// tolerance with the objective.
/// </remarks>
public sealed class Adam<T> : IGradientOptimizer<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    private readonly T _learningRate;
    private readonly T _tolerance;
    private readonly int _maxIterations;
    private readonly T _beta1;
    private readonly T _beta2;
    private readonly T _epsilon;

    /// <param name="learningRate">
    /// About how far to move each input in one step. Start with 0.1 for inputs of a size near 1. One that is much too
    /// large jumps over the minimum and back, and one that is too small needs about $d / \eta$ steps, for a distance
    /// $d$ to the minimum and a learning rate $\eta$.
    /// </param>
    /// <param name="tolerance">
    /// The norm of the gradient to stop at. Start with $10^{-5}$ if the inputs and the objective are of a size near 1.
    /// A larger one stops further from the minimum, and a smaller one takes more steps.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take. Start with 10,000, as thousands are normal. Too few end with MaximumIterations.
    /// </param>
    // 0.9, 0.999 and 1e-8 are the values suggested by the authors of Adam, Kingma and Ba
    // 1e-8 rounds to 0 in a small type such as Half, so use the smallest number above 0 there
    public Adam(T learningRate, T tolerance, int maxIterations)
        : this(
            learningRate,
            tolerance,
            maxIterations,
            T.CreateChecked(0.9),
            T.CreateChecked(0.999),
            T.Max(T.Epsilon, T.CreateChecked(1e-8)))
    {
    }

    /// <summary>
    /// With other averages than usual, which few problems need. beta1 is the share of the average gradient that each
    /// step keeps, usually 0.9: closer to 1 is smoother, but slower to turn. beta2 is the same for the average squared
    /// gradient, usually 0.999. epsilon keeps the division by its root away from 0, usually $10^{-8}$.
    /// </summary>
    /// <inheritdoc cref="Adam{T}(T, T, int)" path="/param" />
    public Adam(
        T learningRate,
        T tolerance,
        int maxIterations,
        T beta1,
        T beta2,
        T epsilon)
    {
        CheckPositive(learningRate, nameof(learningRate));
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);
        if (!T.IsFinite(beta1) || beta1 < T.Zero || beta1 >= T.One)
            throw new ArgumentOutOfRangeException(nameof(beta1), beta1, "beta1 must be at least 0 and below 1");
        if (!T.IsFinite(beta2) || beta2 < T.Zero || beta2 >= T.One)
            throw new ArgumentOutOfRangeException(nameof(beta2), beta2, "beta2 must be at least 0 and below 1");
        CheckPositive(epsilon, nameof(epsilon));

        _learningRate = learningRate;
        _tolerance = tolerance;
        _maxIterations = maxIterations;
        _beta1 = beta1;
        _beta2 = beta2;
        _epsilon = epsilon;
    }

    public OptimizationResult<T> Minimize(Func<Vector<T>, Evaluation<T>> objective, ReadOnlySpan<T> initial)
    {
        // step by m / root(v). m is the average gradient, where pushes that keep changing direction cancel out
        // v is the average squared gradient, so root(v) is the usual size of the gradient
        // if one setting is 100 times as steep as another, its m and root(v) are both 100 times larger,
        // so both settings move at about the same pace
        var iterations = 0;
        var position = ObjectiveEvaluation.StartAt(initial);

        var firstMoment = new Vector<T>(initial.Length); // momentum part
        var secondMoment = new Vector<T>(initial.Length); // RMSProp part

        while (true)
        {
            var evaluation = objective.EvaluateAt(position);
            if (!evaluation.IsFinite) return Stop(TerminationReason.NumericalFailure);

            if (evaluation.Gradient.Norm <= _tolerance) return Stop(TerminationReason.Converged);

            if (iterations >= _maxIterations) return Stop(TerminationReason.MaximumIterations);

            // m_t = beta_1 * m_(t-1) + (1-beta_1) dL/dw_t (FIRST MOMENT)
            // so m_t is the new momentum which is
            // the prior momentum * beta_1 which is a decay term and then + (1-decay) of the deriv of loss w.r.t weights
            firstMoment = _beta1 * firstMoment + (T.One - _beta1) * evaluation.Gradient;

            // then RMSProp part:
            // w_(t+1) = w_t - alpha_t * dL/dw_t / (sqrt(v_t) + eps) (eps avoids division by zero)
            // where v_t = beta_2 * v_(t-1) + (1-beta_2)(dL/dw_t)^2 (SECOND MOMENT)
            var squaredGradient = evaluation.Gradient.PointwiseMultiply(evaluation.Gradient);
            secondMoment = _beta2 * secondMoment + (T.One - _beta2) * squaredGradient;

            // correct for the moments starting at zero
            // m_hat_t = m_t / (1 - beta_1^t)
            // on the first step m = (1 - beta_1) * gradient, which is only a tenth of it when beta_1 = 0.9
            // dividing by 1 - beta_1 gives the whole gradient back. Later beta_1^t fades to 0, so m_hat is about m
            var t = T.CreateChecked(iterations + 1);
            var correctedFirstMoment = firstMoment / (T.One - T.Pow(_beta1, t));

            // v_hat_t = v_t / (1 - beta_2^t)
            var correctedSecondMoment = secondMoment / (T.One - T.Pow(_beta2, t));

            // calc new pos, the final weight update
            // w_(t+1) = w_t - learning_rate * m_hat_t / (root(v_hat_t) + eps) (eps here not in the root!)
            var step = Vector<T>.Create(position.Length, i =>
                correctedFirstMoment[i] / (T.Sqrt(correctedSecondMoment[i]) + _epsilon));
            position -= _learningRate * step;
            iterations++;

            OptimizationResult<T> Stop(TerminationReason reason) =>
                new(position, evaluation.Value, evaluation.Gradient, iterations, reason);
        }
    }
}
