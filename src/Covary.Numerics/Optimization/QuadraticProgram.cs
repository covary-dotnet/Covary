using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The lowest value of $\tfrac{1}{2} x^T H x + c^T x$, where sums of the inputs have limits: the portfolio with the
/// least risk for a return, or the shares of a mixture that add up to 1. $H$ is the Hessian, and $c$ the costs. For the
/// risk of a portfolio, pass 2 times the covariance as $H$, because of the half.
/// </summary>
/// <remarks>
/// Write the limits as for a <see cref="LinearProgram"/>. This is a parametric active set method: it walks from a
/// program with an easy answer to yours. It suits up to about 500 inputs, and the time grows with their number cubed.
/// If no input is squared, use LinearProgram. For amounts of at least 0 that fit readings best, use <see
/// cref="NonNegativeLeastSquares"/>.
/// <para>
/// If the value stays the same along a line, many positions are as low, and this gives one of them.
/// </para>
/// <para>
/// Every answer has passed a check with about 32 digits: no limit is missed, and no slope left, by more than $n + 2$
/// last digits of the terms, for $n$ inputs. If none passes, this throws. That can happen if two constraints agree to
/// about 13 digits, or if a covariance leaves a portfolio with a risk of exactly 0.
/// </para>
/// </remarks>
public sealed class QuadraticProgram
{
    private QuadraticProgram(Vector<double> position, double value, Vector<double> shadowPrices)
    {
        Position = position;
        Value = value;
        ShadowPrices = shadowPrices;
    }

    /// <summary>The inputs that give the lowest value.</summary>
    /// <remarks>
    /// Each input is within its limits exactly. A constraint holds to within rounding, so compare with a little room,
    /// as in <c>sum &lt;= 1 + 1e-9</c>.
    /// </remarks>
    public Vector<double> Position { get; }

    /// <summary>The lowest value.</summary>
    public double Value { get; }

    /// <summary>
    /// For each constraint, how much Value changes for each 1 that its limit moves up, or 0 if that limit does not hold
    /// the answer back.
    /// </summary>
    /// <remarks>
    /// In a portfolio, a price of 0.23 for <c>AtLeast(returns, 0.07)</c> means that a return of 0.08 adds about 0.0023
    /// to the variance. The price itself grows as the limit moves on.
    /// <para>
    /// It is right for a small move. If several limits meet at the answer, a move up and a move down can have different
    /// prices, so move the limit and solve again before you act on it.
    /// </para>
    /// </remarks>
    public Vector<double> ShadowPrices { get; }

    /// <summary>Finds the lowest value of $\tfrac{1}{2} x^THx + c^Tx$, for the Hessian $H$ and the costs $c$.</summary>
    /// <param name="hessian">
    /// The second derivatives, which are 2 times the factors of the squares. For $x^2 + 3y^2$ it is
    /// $\begin{pmatrix} 2 &amp; 0 \\ 0 &amp; 6 \end{pmatrix}$. The value may not bend down in any direction, so a
    /// covariance is always right. If its two halves differ by rounding, up to 6e-6 of the diagonal, their mean is
    /// used, which gives the same value.
    /// </param>
    /// <param name="costs">
    /// What each 1 of an input adds, or zeros. For 3 times the variance less the return, pass <c>3 * 2 * covariance</c>
    /// as the Hessian, and the returns with a minus. Without the 2 it is another portfolio, and nothing warns you.
    /// </param>
    /// <param name="constraints">The limits on sums of the inputs.</param>
    /// <param name="lower">
    /// The least of each input, often zeros. Write <c>[]</c> if there is no such limit, and then an input can go below
    /// 0.
    /// </param>
    /// <param name="upper">The most of each input. Without it, there is no such limit.</param>
    /// <exception cref="CalculationException">
    /// No position keeps every limit, the value can fall without end or bends down, the lowest point depends on the
    /// rounding of the Hessian, or rounding became too large.
    /// </exception>
    public static QuadraticProgram Minimize(
        Matrix<double> hessian,
        ReadOnlySpan<double> costs,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper = default)
    {
        CheckValues(costs, nameof(costs));
        ArgumentNullException.ThrowIfNull(hessian);
        CheckSquare(hessian, costs.Length, nameof(hessian));
        CheckFinite(hessian, nameof(hessian));
        CheckSymmetric(hessian, nameof(hessian));

        var table = SimplexTable.Create(
            new Vector<double>(costs.Length), constraints, lower, upper, hessian.Diagonal().AsSpan());
        CheckDiagonal(MatrixOperations.Symmetric(hessian));
        var program = new ScaledProgram(hessian, costs, table);
        if (program.BendsDown)
            throw new CalculationException(
                "The value bends down in some direction, so a low point may not be the lowest. If hessian is from a " +
                "covariance, look for entries that were rounded, or worked out from different rows of data");

        var result = Solve(program);
        if (result.Outcome == SimplexOutcome.Unbounded && !result.IsFlat)
            throw new CalculationException(
                "The lowest point depends on the rounding of hessian, which is flat to its last digits along " +
                $"{LinearProgram.Inputs(result.Blamed)}. Subtract the mean from what an input is multiplied by, " +
                "such as a year, or give these inputs limits");

        LinearProgram.CheckOutcome(result.Outcome, result.Blamed, costs.Length, "fall", lower.IsEmpty);

        return new QuadraticProgram(
            Vector<double>.From(result.Position), result.Value, Vector<double>.From(result.Prices));
    }

    /// <summary>Leaves far limits out as long as the answer keeps to them, so that they round nothing.</summary>
    private static WalkResult Solve(ScaledProgram program)
    {
        foreach (var part in program.WithoutFarLimits())
        {
            var result = Walk(part);
            if (result is null || result.Outcome == SimplexOutcome.Unbounded) continue;
            if (result.Outcome == SimplexOutcome.Infeasible || part.KeepsToFarLimits(result.Position)) return result;
        }

        return Walk(program) ?? throw LinearProgram.TooMuchRounding();
    }

    /// <summary>
    /// The value only falls without end if there is a position to begin from. So then this looks for one without the
    /// value.
    /// </summary>
    private static WalkResult? Walk(ScaledProgram program)
    {
        var result = WalkOnce(program);
        if (result?.Outcome != SimplexOutcome.Unbounded) return result;

        var other = WalkOnce(program.WithoutValue());
        return other?.Outcome == SimplexOutcome.Optimal ? result : other;
    }

    /// <summary>
    /// Doubles find the way, and pairs of doubles go the last part of it. Where the digits of doubles do not do, pairs
    /// go the whole way.
    /// </summary>
    private static WalkResult? WalkOnce(ScaledProgram program)
    {
        var quick = new Walk<double>(program);
        quick.Go();

        return (quick.IsNear ? Walk<double>.GoOn(quick)?.Go() : null) ?? new Walk<DoubleDouble>(program).Go();
    }

    /// <summary>Checks that the value bends down along no input, which has a clearer message.</summary>
    private static void CheckDiagonal(Matrix<double> hessian)
    {
        for (var i = 0; i < hessian.Rows; i++)
        {
            var isStraight = hessian[i, i] == 0 && hessian.Row(i).ContainsAnyExcept(0);
            if (hessian[i, i] < 0 || isStraight)
                throw new CalculationException(
                    $"The value bends down in some direction, because hessian[{i}, {i}] is {hessian[i, i]}" +
                    (isStraight ? ", and the rest of its row is not" : ""));
        }
    }
}
