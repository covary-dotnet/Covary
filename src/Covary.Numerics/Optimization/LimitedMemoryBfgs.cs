using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The L-BFGS method: BFGS with a limited memory, for thousands of unknowns. For $n$ unknowns Bfgs keeps an
/// $n \times n$ matrix, and this keeps the last 10 steps. It can also keep each input within limits.
/// </summary>
/// <remarks>
/// Converged means that the norm of the gradient, $\lVert \nabla f \rVert$, is at most the tolerance, so scale the
/// tolerance with the objective. It stops in the nearest valley. If there are many, <see cref="DifferentialEvolution"/>
/// searches a whole box. If the objective throws a CalculationException at every length of a step, the search ends with
/// NoFurtherProgress, and the message is lost.
/// </remarks>
public sealed class LimitedMemoryBfgs<T> : IGradientOptimizer<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    // each one costs two vectors. 3 to 20 is the usual range, and SciPy keeps 10 as well
    private const int StepsKept = 10;

    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <inheritdoc cref="Bfgs{T}(T, int)" path="/param" />
    public LimitedMemoryBfgs(T tolerance, int maxIterations)
    {
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    public OptimizationResult<T> Minimize(Func<Vector<T>, Evaluation<T>> objective, ReadOnlySpan<T> initial) =>
        Minimize(objective, initial, Limits<T>.None(initial.Length));

    /// <summary>
    /// Searches for a minimum with every input from <c>lower[i]</c> to <c>upper[i]</c>, and never asks for a value
    /// outside. Leave one of them out, or <c>[]</c>, if there is no limit on that side, and name the other, as in
    /// <c>upper: highest</c>. Or use an infinity for an input without a limit. Two equal limits hold an input where it
    /// is.
    /// </summary>
    /// <remarks>
    /// Converged then means that the gradient is within the tolerance once the inputs that a limit holds are left out:
    /// those that are on it, and where the objective only gets lower beyond it. Such an input is exactly equal to its
    /// limit in the result, and its gradient there is not 0.
    /// <para>
    /// For $x^2$ with $x$ at least 3 the answer is 3, where the gradient is 6. Lower values lie towards 0, but $x$ may
    /// not go there. Moving the limit by a small $d$ would change the lowest value by about $6 d$.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// A limit is NaN, a lower one is above the upper one, or initial is outside of them.
    /// </exception>
    public OptimizationResult<T> Minimize(
        Func<Vector<T>, Evaluation<T>> objective,
        ReadOnlySpan<T> initial,
        ReadOnlySpan<T> lower = default,
        ReadOnlySpan<T> upper = default) =>
        Minimize(objective, initial, CheckedLimits(initial, lower, upper));

    /// <summary>
    /// The same for a function that gives only its value, such as a cost worked out with Math. The gradient is
    /// estimated from values close by, within the limits or on them. So start further inside if the objective has no
    /// value on a limit, as $\log(x)$ has none at 0.
    /// </summary>
    /// <remarks>
    /// Each step asks for at least $2 n + 1$ values for $n$ inputs, so write a gradient if there are many. Scale the
    /// inputs to a size near 1, as the estimate looks $6 \times 10^{-6}$ to each side (in double), and divide the
    /// objective by its usual size. An input held by two equal limits has a gradient of 0, as there is no value beside
    /// it to compare.
    /// <para>
    /// Converged then also means that the objective is higher 0.0025 to each side of each input, unless a limit is
    /// closer. If not, the Reason is NoFurtherProgress, as for a cost in whole cents, a flat floor, an input that
    /// changes nothing, a function that falls without end, or a tolerance too small for so steep an objective. Leave
    /// out any rounding, and start again from another place: the same Value twice is a good sign.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">The limits or initial are not valid, as above.</exception>
    public OptimizationResult<T> Minimize(
        Func<Vector<T>, T> objective,
        ReadOnlySpan<T> initial,
        ReadOnlySpan<T> lower = default,
        ReadOnlySpan<T> upper = default)
    {
        ArgumentNullException.ThrowIfNull(objective);
        var limits = CheckedLimits(initial, lower, upper);

        var found = Minimize(p => objective.EstimateAt(p, limits), initial, limits);

        if (found.Reason != TerminationReason.Converged) return found;

        // the estimate can be 0 where the slope is not
        var isMinimum = objective.IsHigherAround(found.Position, limits)
                        && !objective.CanHideSlope(found.Position, limits, _tolerance);

        return isMinimum ? found : found with { Reason = TerminationReason.NoFurtherProgress };
    }

    private OptimizationResult<T> Minimize(
        Func<Vector<T>, Evaluation<T>> objective, ReadOnlySpan<T> initial, Limits<T> limits)
    {
        // Bfgs steps by p = -H * g, where g is the gradient and H approximates the inverse of the Hessian
        // H starts as a multiple of I, and each step corrects it. H is never needed on its own, only H * g
        // so keep the last few steps in place of H, and make their corrections to g each time
        var iterations = 0;
        var position = ObjectiveEvaluation.StartAt(initial);

        var evaluation = objective.EvaluateAt(position);
        if (!evaluation.IsFinite) return Stop(TerminationReason.NumericalFailure);

        Step[] steps = []; // the latest is last

        while (true)
        {
            // leave the inputs that a limit holds out of the gradient and of the steps kept. What is left is a smaller
            // problem, which has no limits as far as it can see. Without any limits, nothing is left out
            var free = limits.FreeInputs(position, evaluation.Gradient);
            var gradient = evaluation.Gradient.PointwiseMultiply(free);

            if (gradient.Norm <= _tolerance) return Stop(TerminationReason.Converged);

            if (iterations >= _maxIterations) return Stop(TerminationReason.MaximumIterations);

            // p = -H * g
            var known = StepsAmong(free, steps);
            var direction = -InverseHessianTimes(gradient, known, ScaleFrom(known));

            // until some curvature is known, g says how steep the objective is, not how far away the minimum is
            // so try a length of at most 1 first. The search doubles it while the slope is still steep
            if (known.Length == 0) direction *= T.Min(T.One, T.One / direction.Norm);

            if (QuasiNewton.Search(objective, position, evaluation, direction, limits) is not { } next)
            {
                // a limit can cut a step short in one input, and the rest of it can go uphill. -g cut short never does,
                // so forget the steps and go on from there
                var end = position + direction;
                var isCutShort = (limits.Clamp(end) - end).Norm > T.Zero;
                if (known.Length == 0 || !isCutShort) return Stop(TerminationReason.NoFurtherProgress);

                steps = [];
                continue;
            }

            var s = next.Position - position;
            var y = next.Evaluation.Gradient - evaluation.Gradient;
            if (QuasiNewton.ShowsCurvature(s, y)) steps = [.. steps.TakeLast(StepsKept - 1), new Step(s, y)];

            (position, evaluation) = next;
            iterations++;
        }

        OptimizationResult<T> Stop(TerminationReason reason) =>
            new(position, evaluation.Value, evaluation.Gradient, iterations, reason);
    }

    /// <summary>The steps as they look to the free inputs alone, without those that then show no curvature.</summary>
    private static Step[] StepsAmong(Vector<T> free, Step[] steps)
    {
        if (!free.AsSpan().Contains(T.Zero)) return steps;

        return
        [
            .. steps
                .Select(step => new Step(step.S.PointwiseMultiply(free), step.Y.PointwiseMultiply(free)))
                .Where(step => QuasiNewton.ShowsCurvature(step.S, step.Y))
        ];
    }

    /// <summary>The scale where H is scale * I before the corrections, or 1 if no curvature is known yet.</summary>
    private static T ScaleFrom(Step[] steps)
    {
        if (steps.Length == 0) return T.One;

        // most directions are in none of the steps kept, and there H is only the scale. A curvature of c in every
        // direction gives y = c * s, so this is 1 / c. Otherwise it is an average of the 1 / c
        var (s, y) = steps[^1];

        return s.Dot(y) / y.SquaredNorm;
    }

    /// <summary>H * v, where H is scale * I corrected by each step in turn. This is the two-loop recursion.</summary>
    private static Vector<T> InverseHessianTimes(Vector<T> v, ReadOnlySpan<Step> steps, T scale)
    {
        // Bfgs corrects H for the latest step s, which changed the gradient by y, with rho = 1 / (s . y):
        // H_new = (I - rho * s * y^T) * H * (I - rho * y * s^T) + rho * s * s^T
        //
        // multiply by v from the right, and call rho * (s . v) alpha:
        // H_new * v = (I - rho * s * y^T) * H * (v - alpha * y) + alpha * s
        //
        // H * (v - alpha * y) is the same problem with one step fewer. Call its answer r:
        // H_new * v = r - rho * (y . r) * s + alpha * s
        if (steps.IsEmpty) return scale * v;

        var (s, y) = steps[^1];
        var rho = T.One / s.Dot(y);
        var alpha = rho * s.Dot(v);
        var r = InverseHessianTimes(v - alpha * y, steps[..^1], scale);

        return r + (alpha - rho * y.Dot(r)) * s;
    }

    private static Limits<T> CheckedLimits(ReadOnlySpan<T> initial, ReadOnlySpan<T> lower, ReadOnlySpan<T> upper)
    {
        if (IsLeftOut(lower)) lower = Limits<T>.NoLower(initial.Length);
        if (IsLeftOut(upper)) upper = Limits<T>.NoUpper(initial.Length);

        if (lower.Length != initial.Length)
            throw new ArgumentException($"Expected {initial.Length} limits, but got {lower.Length}", nameof(lower));
        if (upper.Length != initial.Length)
            throw new ArgumentException($"Expected {initial.Length} limits, but got {upper.Length}", nameof(upper));

        for (var i = 0; i < initial.Length; i++)
        {
            // !(a <= b) and not a > b, so that NaN is refused too
            if (!(lower[i] <= upper[i]))
                throw new ArgumentException($"lower[{i}] is {lower[i]}, but upper[{i}] is {upper[i]}", nameof(lower));
            if (!(lower[i] <= initial[i] && initial[i] <= upper[i]))
                throw new ArgumentException(
                    $"initial[{i}] is {initial[i]}, but must be from {lower[i]} to {upper[i]}", nameof(initial));
        }

        return new Limits<T>(lower, upper);
    }

    /// <summary>A step s, and the change in gradient y that it caused.</summary>
    private readonly record struct Step(Vector<T> S, Vector<T> Y);
}
