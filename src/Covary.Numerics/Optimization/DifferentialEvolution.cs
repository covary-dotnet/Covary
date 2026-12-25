using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// Differential evolution, a method of global optimisation, for a function with many valleys. The other methods stop
/// at the bottom of the nearest one. This sends many candidates over a box at once, and needs only the values of the
/// objective.
/// </summary>
/// <remarks>
/// Converged means that the candidates have gathered in one place, and not that this is the lowest valley, which no
/// method can know. So run it about three times with one Random, and keep the lowest Value. On 36 test functions with 2
/// to 10 inputs, one run found the lowest in 90% of cases and the best of three in 94%. On two of them none ever did.
/// <para>
/// Suits up to about 20 inputs. For a smooth objective with few valleys, several starts of LimitedMemoryBfgs need
/// fewer values.
/// </para>
/// </remarks>
public sealed class DifferentialEvolution
{
    // enough to spread over a box with one to four inputs
    private const int FewestCandidates = 20;

    private readonly double _tolerance;
    private readonly int _maxIterations;

    /// <param name="tolerance">
    /// How close together the candidates must be at the end, as a share of the box in each input. Start with $10^{-6}$.
    /// </param>
    /// <param name="maxIterations">
    /// The most rounds. Each asks for 5 values of the objective for each input, and at least 20. Two inputs often take
    /// 70 to 160 rounds, five 200 to 900, ten 500 to 3,000 and twenty 1,300 to 8,000.
    /// </param>
    public DifferentialEvolution(double tolerance, int maxIterations)
    {
        CheckPositive(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfNegative(maxIterations);

        _tolerance = tolerance;
        _maxIterations = maxIterations;
    }

    /// <summary>
    /// Searches for the lowest value with every input from <c>lower[i]</c> to <c>upper[i]</c>. The same Random seed
    /// gives the same answer. Running out of rounds does not throw, so check the Reason of the result.
    /// </summary>
    /// <remarks>
    /// A trial beyond a limit is reflected back into the box, and for every fifth candidate it is put on the limit. So
    /// an answer that belongs on a limit is there to within the tolerance, and not always exactly.
    /// <para>
    /// A value that is lower exactly on a limit than beside it, such as a fixed cost that is gone at 0, is often
    /// missed, and the Reason is still Converged. For such an input, search again with lower and upper both on that
    /// limit, and keep the lower Value.
    /// </para>
    /// <para>
    /// The objective may jump, and may return infinity or NaN where it has no value. With flat steps, as in a cost of
    /// whole boxes, the candidates may never gather, and the Reason is then MaximumIterations.
    /// </para>
    /// </remarks>
    public OptimizationResult<double> Minimize(
        Func<Vector<double>, double> objective, ReadOnlySpan<double> lower, ReadOnlySpan<double> upper, Random random)
    {
        ArgumentNullException.ThrowIfNull(objective);
        ArgumentNullException.ThrowIfNull(random);
        CheckBox(lower, upper);

        var inputs = lower.Length;
        var limits = new Limits<double>(lower, upper);
        var lowest = Vector<double>.From(lower);
        var width = Vector<double>.From(upper) - lowest;

        var candidates = new Candidate[Math.Max(FewestCandidates, 5 * inputs)];
        for (var i = 0; i < candidates.Length; i++)
        {
            candidates[i] = Measure(Vector<double>.Create(inputs, j => lowest[j] + width[j] * random.NextDouble()));
        }

        for (var iterations = 0; ; iterations++)
        {
            if (HaveGathered(candidates, width)) return Stop(TerminationReason.Converged);
            if (iterations >= _maxIterations) return Stop(TerminationReason.MaximumIterations);

            for (var i = 0; i < candidates.Length; i++)
            {
                // most trials beyond a limit are reflected back inside. If all were put on it, the candidates could
                // gather there beside a lower point: b - c is then 0, and none can leave
                // a few do go onto it, because the lowest value can be there alone. An order of 0 has no delivery cost
                var next = NextTrial(candidates, i, random);
                var trial = Measure(GoesOntoLimits(i) ? limits.Clamp(next) : limits.Reflect(next));

                // also if they are equal, so that the candidates can cross a flat part
                if (trial.Value <= candidates[i].Value) candidates[i] = trial;
            }

            OptimizationResult<double> Stop(TerminationReason reason)
            {
                var best = candidates.MinBy(candidate => candidate.Value);
                if (!double.IsFinite(best.Value)) reason = TerminationReason.NumericalFailure;

                return new(best.Position, best.Value, Gradient: null, iterations, reason);
            }
        }

        Candidate Measure(Vector<double> position)
        {
            var value = objective(position[..]); // a copy, because the objective may change the vector it is given
            return new Candidate(position, double.IsNaN(value) ? double.PositiveInfinity : value);
        }
    }

    private static Vector<double> NextTrial(Candidate[] candidates, int current, Random random)
    {
        // trial = a + scale * (b - c), for three candidates drawn at random. From a = (1, 1), b = (4, 2) and c = (2, 6)
        // with a scale of 0.5, that is (1, 1) + 0.5 * (2, -4) = (2, -1)
        // b - c is about as long as the candidates are apart. So the steps are long at first, and get shorter by
        // themselves as the candidates gather in a valley
        // the three differ, because with b = c the trial would copy a, and copies gather before they have searched
        // one of them at least never goes onto a limit, or all three could lie on it, and the trial would follow them
        var (a, b, c) = (0, 0, 0);
        while (a == b || b == c || a == c || (GoesOntoLimits(a) && GoesOntoLimits(b) && GoesOntoLimits(c)))
        {
            (a, b, c) = (Draw(), Draw(), Draw());
        }

        var scale = 0.5 + 0.5 * random.NextDouble();
        var step = candidates[a].Position + scale * (candidates[b].Position - candidates[c].Position);

        // take only some inputs from it, and at least one. If each input has a best value of its own, changing few at a
        // time keeps those already found. If they depend on each other, they must change together. So vary the share
        var own = candidates[current].Position;
        var share = random.NextDouble();
        var always = random.Next(own.Length);

        return Vector<double>.Create(own.Length, i => i == always || random.NextDouble() < share ? step[i] : own[i]);

        int Draw() => random.Next(candidates.Length);
    }

    // with more of them, the candidates can still gather on a limit beside a lower point. With fewer, a value that is
    // lowest on the limit alone is missed more often
    private static bool GoesOntoLimits(int candidate) => candidate % 5 == 0;

    private bool HaveGathered(Candidate[] candidates, Vector<double> width)
    {
        for (var i = 0; i < width.Length; i++)
        {
            var lowest = candidates.Min(candidate => candidate.Position[i]);
            var highest = candidates.Max(candidate => candidate.Position[i]);
            if (highest - lowest > _tolerance * width[i]) return false;
        }

        return true;
    }

    private static void CheckBox(ReadOnlySpan<double> lower, ReadOnlySpan<double> upper)
    {
        CheckValues(lower, nameof(lower));
        CheckValues(upper, nameof(upper));
        if (upper.Length != lower.Length)
            throw new ArgumentException($"Expected {lower.Length} limits, but got {upper.Length}", nameof(upper));

        for (var i = 0; i < lower.Length; i++)
        {
            if (lower[i] > upper[i])
                throw new ArgumentException($"lower[{i}] is {lower[i]}, but upper[{i}] is {upper[i]}", nameof(lower));
            if (!double.IsFinite(upper[i] - lower[i]))
                throw new ArgumentException(
                    $"The box is too wide for a double in input {i}. Give limits where the answer could be",
                    nameof(upper));
        }
    }

    private readonly record struct Candidate(Vector<double> Position, double Value);
}
