using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// A <see cref="LinearProgram"/> where inputs must be whole numbers, such as how many vans to send. An input from 0 to
/// 1 is a yes or a no, such as whether to choose a project.
/// </summary>
/// <remarks>
/// Rounding the answer of a LinearProgram is not enough. It can break a limit, or miss a better answer.
/// <para>
/// This is branch and bound. It suits up to about 50 inputs, and often more. The time depends on the numbers more than
/// on how many there are, and can double with each input. For larger problems, use a solver such as HiGHS.
/// </para>
/// <para>
/// There are no shadow prices, because a whole answer does not follow a limit that moves a little. Solve again with
/// the other limit.
/// </para>
/// </remarks>
public sealed class IntegerProgram
{
    private IntegerProgram(Vector<double> position, double value)
    {
        Position = position;
        Value = value;
    }

    /// <summary>The inputs that give the lowest or highest value. Those that must be whole are so exactly.</summary>
    /// <remarks>
    /// A whole input may miss its limit by $10^{-12}$ of it, but at most $10^{-6}$, so 3 is allowed if upper is
    /// <c>0.3 / 0.1</c>. A sum of whole inputs may miss its limit by $10^{-12}$ of its terms, and one with a fraction
    /// by $10^{-9}$, as in a <see cref="LinearProgram"/>. If the factors are whole too and the terms stay below
    /// $2^{53}$, that is at most $10^{-6}$, or the last digits of a larger limit. If several positions are equally
    /// good, this is one of them.
    /// </remarks>
    public Vector<double> Position { get; }

    /// <summary>The lowest or highest value, which is the sum at Position.</summary>
    public double Value { get; }

    /// <summary>
    /// Finds the lowest value of $\sum_i c_i x_i$ for the costs $c_i$, where the $x_i$ are whole numbers.
    /// </summary>
    /// <param name="costs">What each 1 of an input costs.</param>
    /// <param name="constraints">The limits on sums of the inputs.</param>
    /// <param name="lower">The least of each input, often zeros, or <c>[]</c> if there is no such limit.</param>
    /// <param name="upper">The most of each input. Without it, there is no such limit.</param>
    /// <param name="fractional">The inputs that need not be whole, such as <c>[2]</c> for litres in input 2.</param>
    /// <param name="tolerance">
    /// How far Value may be from the best. A search often finds a good answer early, and then takes long to prove that
    /// nothing is better.
    /// </param>
    /// <param name="maxBranches">How many branches to look into before it gives up. Each is a linear program.</param>
    /// <exception cref="CalculationException">
    /// No position keeps every limit, the value can fall without end, or rounding became too large in a branch, at the
    /// limits of a <see cref="LinearProgram"/>. Or maxBranches was reached, and the message then says how good the best
    /// answer so far is.
    /// </exception>
    public static IntegerProgram Minimize(
        ReadOnlySpan<double> costs,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper = default,
        ReadOnlySpan<int> fractional = default,
        double tolerance = 0,
        int maxBranches = 10_000)
    {
        CheckValues(costs, nameof(costs));

        return Solve(costs, sign: 1, constraints, lower, upper, fractional, tolerance, maxBranches);
    }

    /// <summary>
    /// Finds the highest value of $\sum_i g_i x_i$ for the gains $g_i$, where the $x_i$ are whole numbers.
    /// </summary>
    /// <param name="gains">What each 1 of an input brings in.</param>
    /// <param name="constraints">The limits on sums of the inputs.</param>
    /// <param name="lower">The least of each input, as in Minimize.</param>
    /// <param name="upper">The most of each input. Without it, there is no such limit.</param>
    /// <param name="fractional">The inputs that need not be whole, as in Minimize.</param>
    /// <param name="tolerance">How far Value may be from the best, as in Minimize.</param>
    /// <param name="maxBranches">How many branches to look into before it gives up, as in Minimize.</param>
    /// <exception cref="CalculationException">
    /// No position keeps every limit, the value can rise without end, or rounding became too large in a branch, at the
    /// limits of a <see cref="LinearProgram"/>. Or maxBranches was reached, and the message then says how good the best
    /// answer so far is.
    /// </exception>
    public static IntegerProgram Maximize(
        ReadOnlySpan<double> gains,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper = default,
        ReadOnlySpan<int> fractional = default,
        double tolerance = 0,
        int maxBranches = 10_000)
    {
        CheckValues(gains, nameof(gains));

        return Solve(gains, sign: -1, constraints, lower, upper, fractional, tolerance, maxBranches);
    }

    private static IntegerProgram Solve(
        ReadOnlySpan<double> factors,
        int sign,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper,
        ReadOnlySpan<int> fractional,
        double tolerance,
        int maxBranches)
    {
        CheckNotNegative(tolerance, nameof(tolerance));
        ArgumentOutOfRangeException.ThrowIfLessThan(maxBranches, 1);
        bool[] isWhole = [.. Enumerable.Repeat(true, factors.Length)];
        foreach (var j in fractional)
        {
            if (j < 0 || j >= isWhole.Length)
                throw new ArgumentException($"There is no input {j}. The first is 0", nameof(fractional));
            isWhole[j] = false;
        }

        // a limit of 0.3 / 0.1 is 2.9999999999999996, and means 3
        var low = SimplexTable.LimitsOr(double.NegativeInfinity, lower, factors.Length, nameof(lower));
        var high = SimplexTable.LimitsOr(double.PositiveInfinity, upper, factors.Length, nameof(upper));
        for (var j = 0; j < factors.Length; j++)
        {
            if (isWhole[j]) (low[j], high[j]) = (WithoutRounding(low[j]), WithoutRounding(high[j]));
        }

        // with fractions it is easier, so if this has no answer, there is none. It also checks the arguments
        var costs = sign * Vector<double>.From(factors);
        var relaxed = new Simplex(SimplexTable.Create(costs, constraints, [.. low], [.. high]));
        var outcome = relaxed.Solve();

        // a value without end means nothing if no whole position keeps the limits, so without costs, look for one first
        if (outcome == SimplexOutcome.Unbounded)
            Solve(new double[factors.Length], sign, constraints, lower, upper, fractional, tolerance, maxBranches);
        LinearProgram.CheckOutcome(
            outcome, relaxed.Blamed, factors.Length, sign > 0 ? "fall" : "rise", hasNoLower: lower.IsEmpty);

        for (var j = 0; j < factors.Length; j++)
        {
            if (!isWhole[j]) continue;

            var (least, most) = (low[j], high[j]);
            (low[j], high[j]) = (Math.Ceiling(least), Math.Floor(most));
            if (low[j] > high[j])
                throw new ArgumentException(
                    $"No whole number is from lower[{j}], {least}, to upper[{j}], {most}", nameof(lower));
        }

        // a row for each constraint, and the one to minimise last
        var rows = new Matrix<double>(constraints.Length + 1, factors.Length);
        costs.AsSpan().CopyTo(rows.WritableRow(constraints.Length));
        for (var i = 0; i < constraints.Length; i++)
        {
            constraints[i].Factors.CopyTo(rows.WritableRow(i));
            low.Add(constraints[i].Lower);
            high.Add(constraints[i].Upper);
        }

        var search = new BranchAndBound(rows, isWhole, tolerance);
        var isFinished = search.Solve([.. low], [.. high], maxBranches);
        if (search.Best is not { } best)
            throw new CalculationException(isFinished
                ? "Every position that keeps the limits has a fraction where a whole number must be"
                : $"No whole position was found in {maxBranches} branches, and there may be none");

        var position = Vector<double>.Create(best.Length, j => best[j] + 0.0); // -0 + 0 is 0
        var value = position.Dot(Vector<double>.From(factors));
        var possible = sign * search.Bound;
        if (!isFinished)
            throw new CalculationException(
                $"After {maxBranches} branches the best value is {value}, but {possible} may be possible. Allow more " +
                $"branches, or accept an answer like this one with a tolerance of {Math.Abs(value - possible)}");

        return new IntegerProgram(position, value);
    }

    /// <summary>The whole number that a limit is, apart from rounding, or else the limit itself.</summary>
    private static double WithoutRounding(double limit)
    {
        // a long sum loses more digits than one division: 0.1 added up 1,000 times is 99.9999999999986
        var rounding = Math.Min(1e-12 * Math.Abs(limit), 1e-6);

        return Math.Abs(limit - Math.Round(limit)) <= rounding ? Math.Round(limit) : limit;
    }
}
