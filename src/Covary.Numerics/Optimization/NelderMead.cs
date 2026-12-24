using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The Nelder-Mead method, which needs only the values of the objective, and checks its answer with a second search
/// from there. It moves a simplex downhill: a triangle for two inputs, and always one corner more than there are
/// inputs. Suits up to about 10 inputs. If there is a gradient, Bfgs is faster and more reliable.
/// </summary>
/// <remarks>
/// Converged means that the simplex shrank to within the tolerance, and that a second search with a new simplex found
/// nothing better beyond that tolerance and met no limit. It can still be a point that is not a minimum, because the
/// method never sees a slope. If there are many valleys, <see cref="DifferentialEvolution"/> searches a whole box.
/// </remarks>
public sealed class NelderMead<T>
    where T : System.Numerics.IFloatingPointIeee754<T>
{
    private readonly T _initialStep;
    private readonly T _tolerance;
    private readonly int _maxIterations;

    /// <param name="initialStep">
    /// How far to move each input at first. Choose a distance that changes the objective clearly, such as 0.5 for
    /// inputs of a size near 1, and scale the inputs so that one distance suits them all.
    /// </param>
    /// <param name="tolerance">
    /// How close the other corners must be to the best one at the end. Start with 1e-6. In double, less than about 1e-8
    /// rarely helps, because the objective barely changes so close to its minimum.
    /// </param>
    /// <param name="maxIterations">
    /// The most steps to take. Two inputs often take about 100, five about 500, and ten 1,000 to 6,000. Most steps need
    /// one or two values of the objective.
    /// </param>
    public NelderMead(T initialStep, T tolerance, int maxIterations)
    {
        CheckPositive(initialStep, nameof(initialStep));
        CheckPositive(tolerance, nameof(tolerance));
        if (tolerance >= initialStep)
            throw new ArgumentOutOfRangeException(
                nameof(tolerance), tolerance, $"tolerance must be below initialStep, which is {initialStep}");
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _initialStep = initialStep;
        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    /// <summary>
    /// Searches from initial for a minimum. Running out of steps does not throw, so check the Reason of the result.
    /// </summary>
    /// <remarks>
    /// The objective may return infinity or NaN beyond a limit. The search stays inside, but can stop beside the limit
    /// too early, and the Reason is then NoFurtherProgress. Start again from the answer with a smaller initialStep. If
    /// each input has limits of its own, LimitedMemoryBfgs takes them.
    /// <para>
    /// The Reason is the same if rounding hides initialStep at the answer. Then start again with a larger one.
    /// </para>
    /// </remarks>
    public OptimizationResult<T> Minimize(Func<Vector<T>, T> objective, ReadOnlySpan<T> initial)
    {
        ArgumentNullException.ThrowIfNull(objective);
        CheckValues(initial, nameof(initial));

        var start = Vector<T>.From(initial);
        var step = _initialStep;
        var stuck = FirstStuckInput(start, step);
        if (stuck >= 0)
            throw new ArgumentException(
                $"initialStep is too small to move input {stuck}, which is {start[stuck]}", nameof(initial));

        var found = Search(objective, start, step, _maxIterations);

        // a simplex can go flat and then shrink on a slope, so check with a new one from there. It steps the other
        // way, because the same simplex could go flat again. If it finds something better, check that too
        while (found.Reason is TerminationReason.Converged or TerminationReason.NoFurtherProgress)
        {
            step = -step;

            // the numbers around the answer are too far apart for this step, so there is no way to check it
            if (FirstStuckInput(found.Position, step) >= 0)
                return found with { Reason = TerminationReason.NoFurtherProgress };

            var check = Search(objective, found.Position, step, _maxIterations - found.Iterations);
            var isConfirmed = check.Value >= found.Value || AreClose(check.Position, found.Position);

            found = check with { Iterations = found.Iterations + check.Iterations };
            if (isConfirmed) break;
        }

        return found;
    }

    /// <summary>Moves one simplex downhill until it is small.</summary>
    private OptimizationResult<T> Search(Func<Vector<T>, T> objective, Vector<T> initial, T step, int maxIterations)
    {
        var metLimit = false;
        Corner Measure(Vector<T> position)
        {
            var value = objective(position[..]); // a copy, because the objective may change the vector it is given
            if (T.IsNaN(value)) value = T.PositiveInfinity;
            metLimit |= T.IsPositiveInfinity(value);
            return new Corner(position, value);
        }

        var simplex = SimplexAt(initial, step).Select(Measure).ToArray();
        for (var iterations = 0; ; iterations++)
        {
            simplex = simplex.OrderBy(corner => corner.Value).ToArray();
            var best = simplex[0];

            if (!T.IsFinite(best.Value)) return Stop(TerminationReason.NumericalFailure);

            // beside a limit a simplex can go flat against it, so being small says less there
            if (simplex.All(corner => AreClose(corner.Position, best.Position)))
                return Stop(metLimit ? TerminationReason.NoFurtherProgress : TerminationReason.Converged);

            if (iterations >= maxIterations) return Stop(TerminationReason.MaximumIterations);

            simplex = Step(Measure, simplex);

            OptimizationResult<T> Stop(TerminationReason reason) =>
                new(best.Position, best.Value, Gradient: null, iterations, reason);
        }
    }

    /// <summary>The index of the first input that the step cannot change, because of rounding, or -1.</summary>
    private static int FirstStuckInput(Vector<T> position, T step) =>
        Array.FindIndex(position.ToArray(), x => x + step == x);

    /// <summary>The start, and one more corner along each axis.</summary>
    private static Vector<T>[] SimplexAt(Vector<T> initial, T step)
    {
        var corners = Enumerable.Range(0, initial.Length + 1).Select(_ => initial[..]).ToArray();
        for (var i = 0; i < initial.Length; i++)
        {
            corners[i + 1][i] += step;
        }

        return corners;
    }

    /// <summary>Replaces the worst corner, or shrinks the simplex. The corners are sorted, best first.</summary>
    private static Corner[] Step(Func<Vector<T>, Corner> measure, Corner[] simplex)
    {
        // the worst corner is uphill of the others, so go from it through their centre and out on the other side,
        // to center + length * (center - worst):
        //
        // length   -1       -1/2        0        1/2         1                    2
        //        worst   contracted   center  contracted  reflected            expanded
        var others = simplex[..^1];
        var (best, worst) = (simplex[0], simplex[^1]);
        var two = T.CreateChecked(2);

        var center = others.Select(corner => corner.Position).Aggregate((sum, position) => sum + position)
                     / T.CreateChecked(others.Length);
        Corner Along(T length) => measure(center + length * (center - worst.Position));

        var reflected = Along(T.One);
        if (reflected.Value < best.Value)
        {
            var expanded = Along(two); // downhill, so try further
            return [.. others, expanded.Value < reflected.Value ? expanded : reflected];
        }

        if (reflected.Value < others[^1].Value) return [.. others, reflected];

        // the reflected corner would be the worst again, so the simplex is too large. Try half the distance
        var contracted = Along(reflected.Value < worst.Value ? T.One / two : -T.One / two);
        if (contracted.Value < T.Min(reflected.Value, worst.Value)) return [.. others, contracted];

        // that is no better either, so move every corner halfway to the best one
        return [best, .. simplex[1..].Select(corner => measure((best.Position + corner.Position) / two))];
    }

    private bool AreClose(Vector<T> a, Vector<T> b) => (a - b).Norm <= _tolerance;

    private readonly record struct Corner(Vector<T> Position, T Value);
}
