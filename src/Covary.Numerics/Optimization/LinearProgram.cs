using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The lowest or highest value of a sum of the inputs, $c_1 x_1 + \dots + c_n x_n$, where other sums of them have
/// limits: the cheapest diet with enough energy, or the best use of two machines. Begin the file with
/// <c>using static Covary.Numerics.Optimization.LinearConstraint;</c> and a limit is <c>AtMost([3, 2], 18)</c>.
/// </summary>
/// <remarks>
/// This is the simplex method, and suits up to about 500 constraints. A step takes time proportional to the inputs
/// times the constraints, also where a factor is 0. For thousands of constraints, use a solver such as HiGHS.
/// <para>
/// Rounding can hide the answer if two constraints agree to 7 digits or more, or to 2 if many positions are equally
/// good. It also can if factors are over $10^3$ apart and no choice of units brings them together, but rarely below
/// $10^6$. Some of these programs are still solved, and the others throw. But from 9 digits, or $10^9$, the value can
/// also be wrong. So leave out a constraint that nearly repeats another.
/// </para>
/// <para>If only whole numbers make sense, such as how many vans to send, use <see cref="IntegerProgram"/>.</para>
/// </remarks>
public sealed class LinearProgram
{
    private LinearProgram(Vector<double> position, double value, Vector<double> shadowPrices)
    {
        Position = position;
        Value = value;
        ShadowPrices = shadowPrices;
    }

    /// <summary>The inputs that give the lowest or highest value.</summary>
    /// <remarks>
    /// Each input is within its limits exactly. A constraint may miss its limit by up to $10^{-9}$ of its terms, so
    /// compare with a little room, as in <c>sum &lt;= 18 + 1e-7</c>. If several positions are equally good, this is one
    /// of them.
    /// </remarks>
    public Vector<double> Position { get; }

    /// <summary>The lowest or highest value, which is the sum at Position.</summary>
    public double Value { get; }

    /// <summary>
    /// For each constraint, how much Value changes for each 1 that its limit moves up, or 0 if that limit does not hold
    /// the answer back.
    /// </summary>
    /// <remarks>
    /// In a cheapest diet, a price of 0.006 for <c>AtLeast(energy, 2000)</c> means that asking for 2001 costs 0.006
    /// more. A price of -0.006 for <c>AtMost(energy, 2000)</c> means that allowing 2001 costs 0.006 less.
    /// <para>
    /// It is right for a small move. If several limits meet at the answer, a move up and a move down can have different
    /// prices, so move the limit and solve again before you act on it.
    /// </para>
    /// </remarks>
    public Vector<double> ShadowPrices { get; }

    /// <summary>Finds the lowest value of $\sum_i c_i x_i$ for the costs $c_i$.</summary>
    /// <param name="costs">What each 1 of an input costs.</param>
    /// <param name="constraints">The limits on sums of the inputs.</param>
    /// <param name="lower">
    /// The least of each input, often zeros. Write <c>[]</c> if there is no such limit, and then an input can go below
    /// 0.
    /// </param>
    /// <param name="upper">The most of each input. Without it, there is no such limit.</param>
    /// <exception cref="CalculationException">
    /// No position keeps every limit, the value can fall without end, or rounding became too large: a constraint would
    /// miss its limit by over $10^{-9}$ of its terms, the value may be off by over $10^{-5}$ of its terms, or it is not
    /// certain whether any position keeps every limit.
    /// </exception>
    public static LinearProgram Minimize(
        ReadOnlySpan<double> costs,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper = default)
    {
        CheckValues(costs, nameof(costs));

        return Solve(Vector<double>.From(costs), sign: 1, constraints, lower, upper);
    }

    /// <summary>Finds the highest value of $\sum_i g_i x_i$ for the gains $g_i$.</summary>
    /// <param name="gains">What each 1 of an input brings in.</param>
    /// <param name="constraints">The limits on sums of the inputs.</param>
    /// <param name="lower">The least of each input, as in Minimize.</param>
    /// <param name="upper">The most of each input. Without it, there is no such limit.</param>
    /// <exception cref="CalculationException">
    /// No position keeps every limit, the value can rise without end, or rounding became too large: a constraint would
    /// miss its limit by over $10^{-9}$ of its terms, the value may be off by over $10^{-5}$ of its terms, or it is not
    /// certain whether any position keeps every limit.
    /// </exception>
    public static LinearProgram Maximize(
        ReadOnlySpan<double> gains,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper = default)
    {
        CheckValues(gains, nameof(gains));

        // the highest value is where its negative is lowest
        return Solve(Vector<double>.From(gains), sign: -1, constraints, lower, upper);
    }

    private static LinearProgram Solve(
        Vector<double> factors,
        int sign,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper)
    {
        var table = SimplexTable.Create(sign * factors, constraints, lower, upper);
        var simplex = new Simplex(table);
        CheckOutcome(simplex.Solve(), simplex.Blamed, factors.Length, sign > 0 ? "fall" : "rise", lower.IsEmpty);

        var prices = Vector<double>.From([.. simplex.ShadowPrices.Select(price => sign * price + 0)]); // -0 + 0 is 0

        return new LinearProgram(table.Position, factors.Dot(table.Position), prices);
    }

    /// <summary>Throws if there is no answer, and says why. A quadratic program ends in the same ways.</summary>
    internal static void CheckOutcome(
        SimplexOutcome outcome, IEnumerable<int> blamed, int inputs, string change, bool hasNoLower)
    {
        switch (outcome)
        {
            case SimplexOutcome.Infeasible:
                throw new CalculationException($"These cannot all be true at once: {Conflict(blamed, inputs)}");
            case SimplexOutcome.Unbounded:
                throw new CalculationException(
                    $"The value can {change} without end, as nothing stops {Inputs(blamed)}" +
                    (hasNoLower ? ". A limit may be missing, such as 0 in lower" : ""));
            case SimplexOutcome.NotFound:
                throw TooMuchRounding();
        }
    }

    internal static CalculationException TooMuchRounding() => new(
        "No answer was found, because rounding became too large. Two constraints may be nearly the same, or one has " +
        "very large and very small factors");

    /// <summary>Names what is in conflict, as in constraints[0], [2], and the limits of inputs 1, 3.</summary>
    private static string Conflict(IEnumerable<int> variables, int inputs)
    {
        var constraints = variables.Where(v => v >= inputs).Order().Select(v => $"[{v - inputs}]").ToArray();
        var limits = variables.Where(v => v < inputs).ToArray();

        var first = "constraints" + string.Join(", ", constraints);
        return limits.Length == 0 ? first : $"{first}, and the limits of {Inputs(limits)}";
    }

    private static string Inputs(IEnumerable<int> inputs)
    {
        var numbers = inputs.Order().ToArray();

        return (numbers.Length == 1 ? "input " : "inputs ") + string.Join(", ", numbers);
    }
}
