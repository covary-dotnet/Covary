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
/// Write the limits as for a <see cref="LinearProgram"/>. This is an active set method, and suits up to about 300
/// inputs. If no input is squared, use LinearProgram, which solves more of them. For amounts of at least 0 that fit
/// readings best, use <see cref="NonNegativeLeastSquares"/>, which keeps more digits.
/// <para>
/// If the value stays the same along a line, many positions are as low, and this gives one of them. Give the inputs
/// limits then, because digits are lost if it is far away.
/// </para>
/// <para>
/// The answer can be wrong without an error if two constraints agree to 8 digits or more, or if one is that close to a
/// sum of others. So leave out a constraint that nearly repeats another. It can also be wrong if a cost is below about
/// $10^{-7}$ of the terms of $Hx$, such as $-0.002z$ beside $(2x + y - z)^2 / 2$ with inputs of $2 \cdot 10^8$.
/// </para>
/// <para>
/// Some programs that have an answer throw. A portfolio can if an asset has a variance of 0, or below about $10^{-9}$
/// of the largest, mostly where it pays exactly the return that is asked for. Give it $10^{-8}$ of the largest, which
/// changes the shares by about a millionth. Two constraints that agree to as few as 2 digits can also make it throw.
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
    /// Each input is within its limits exactly. A constraint may miss its limit by about $10^{-9}$ of its terms, so
    /// compare with a little room, as in <c>sum &lt;= 1 + 1e-7</c>.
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
    /// No position keeps every limit, the value can fall without end or bends down, or rounding became too large: the
    /// search did not end, or it ended where a limit is broken or the value still falls.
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

        // x . H . x is the same for H and for the mean of H and H^T, but only the mean has the slopes H * x + c
        hessian = MatrixOperations.Symmetric(hessian);

        // without costs, the simplex method stops at the first corner that keeps every limit
        var inputs = costs.Length;
        var bends = hessian.Diagonal().ToArray();
        var table = SimplexTable.Create(new Vector<double>(inputs), constraints, lower, upper, bends);
        CheckBendsUp(hessian);
        var simplex = new Simplex(table);
        LinearProgram.CheckOutcome(simplex.Solve(), simplex.Blamed, inputs, "fall", lower.IsEmpty);

        var factors = Vector<double>.From(costs);
        var search = new ActiveSet(table, hessian, factors);
        LinearProgram.CheckOutcome(search.Solve(), search.Blamed, inputs, "fall", lower.IsEmpty);

        var x = table.Position;
        var prices = Vector<double>.From([.. search.ShadowPrices.Select(price => price + 0)]); // -0 + 0 is 0

        return new QuadraticProgram(x, x.Dot(hessian * x) / 2 + factors.Dot(x), prices);
    }

    /// <summary>
    /// Checks that the value bends down in no direction. If it does, a point can be lower than all near it, and still
    /// not the lowest.
    /// </summary>
    private static void CheckBendsUp(Matrix<double> hessian)
    {
        for (var i = 0; i < hessian.Rows; i++)
        {
            var isStraight = hessian[i, i] == 0 && hessian.Row(i).ContainsAnyExcept(0);
            if (hessian[i, i] < 0 || isStraight)
                throw new CalculationException(
                    $"The value bends down in some direction, because hessian[{i}, {i}] is {hessian[i, i]}" +
                    (isStraight ? ", and the rest of its row is not" : ""));
        }

        // in units where the diagonal is 1, each entry is rounded by about 1e-16, and so is each of n subtractions
        var n = hessian.Rows;
        var units = Vector<double>.Create(n, i => hessian[i, i] == 0 ? 1 : 1 / Math.Sqrt(hessian[i, i]));
        var scaled = Matrix<double>.CreateSymmetric(n, (i, j) => hessian[i, j] * units[i] * units[j]);
        try
        {
            PivotedCholesky<double>.Factorize(scaled, 1e-15 * (n + 10));
        }
        catch (CalculationException)
        {
            throw new CalculationException(
                "The value bends down in some direction, so a low point may not be the lowest. If hessian is from a " +
                "covariance, look for entries that were rounded, or worked out from different rows of data");
        }
    }
}
