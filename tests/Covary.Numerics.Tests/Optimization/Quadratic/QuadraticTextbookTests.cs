using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Problems with published answers, from Hock and Schittkowski, Test Examples for Nonlinear Programming Codes (1981),
/// and from the set of Maros and Meszaros (1999). The fractions solve the conditions of the lowest point by hand, and
/// agree with every digit that was published.
/// </summary>
public class QuadraticTextbookTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_ForHockAndSchittkowski21_StopsOnTheLimitOfAnInput() =>
        // x^2 / 100 + y^2, published with -100 as -99.96
        Solves([[0.02, 0], [0, 2]], [0, 0], [AtLeast([10, -1], 10)], [2, -50], [50, 50], 0.04, [2, 0]);

    [Fact]
    public void Minimize_ForBeale35_SharesTheLimitOfASum() =>
        // published with 9 as 1/9
        Solves(
            [[4, 2, 2], [2, 4, 0], [2, 0, 2]], [-8, -6, -4], [AtMost([1, 1, 2], 3)], [0, 0, 0],
            [Infinity, Infinity, Infinity], 1.0 / 9 - 9, [4.0 / 3, 7.0 / 9, 4.0 / 9]);

    [Theory]
    [InlineData(1, 4, -6, 1, 1, 1, 1, 1, 1)] // 51, published with 6 as 0
    [InlineData(4, 0, 1859.0 / 349 - 6, -33, 11, 180, -158, 11, 349)] // 52, as 5.32664756
    [InlineData(1, 0, 176.0 / 43 - 6, -33, 11, 27, -5, 11, 43)] // 53, as 4.09302326
    public void Minimize_ForHuang_SolvesThreeEqualities(
        double first, double sum, double value, double a, double b, double c, double d, double e, double below)
    {
        // (first * a - b)^2 + (b + c - 2)^2 + (d - 1)^2 + (e - 1)^2
        double[][] hessian =
        [
            [2 * first * first, -2 * first, 0, 0, 0], [-2 * first, 4, 2, 0, 0], [0, 2, 2, 0, 0], [0, 0, 0, 2, 0],
            [0, 0, 0, 0, 2],
        ];
        LinearConstraint[] equalities =
            [Exactly([1, 3, 0, 0, 0], sum), Exactly([0, 0, 1, 1, -2], 0), Exactly([0, 1, 0, 0, -1], 0)];

        Solves(
            hessian, [0, -4, -4, -2, -2], equalities, [-10, -10, -10, -10, -10], [10, 10, 10, 10, 10], value,
            [a / below, b / below, c / below, d / below, e / below]);
    }

    [Fact]
    public void Minimize_ForHockAndSchittkowski76_HoldsTwoOfThreeSums() =>
        // published as -4.68181818
        Solves(
            [[2, 0, -1, 0], [0, 1, 0, 0], [-1, 0, 2, 1], [0, 0, 1, 1]], [-1, -3, 1, -1],
            [AtMost([1, 2, 1, 1], 5), AtMost([3, 1, 2, -1], 4), AtLeast([0, 1, 4, 0], 1.5)], [0, 0, 0, 0],
            [Infinity, Infinity, Infinity, Infinity], -103.0 / 22, [3.0 / 11, 23.0 / 11, 0, 6.0 / 11]);

    [Fact]
    public void Minimize_ForZecevic2_GivesThePublishedValue() =>
        Solves(
            [[0, 0], [0, 4]], [-2, -3], [AtMost([1, 1], 2), AtMost([1, 4], 4)], [0, 0], [10, 10], -4.125,
            [1.75, 0.25]);

    [Fact]
    public void Minimize_ForHockAndSchittkowski118_PlansFivePeriodsForThePublishedCost()
    {
        // three products over five periods. Each may change by a few units from one to the next, and the periods need
        // 60, 50, 70, 85 and 100 in all
        const int Periods = 5;
        var n = 3 * Periods;
        double[] For(double first, double second, double third) =>
            [.. Enumerable.Range(0, n).Select(j => (j % 3) switch { 0 => first, 1 => second, _ => third })];

        var squares = For(0.0002, 0.0002, 0.0003);
        double[] needs = [60, 50, 70, 85, 100];
        var changes = Enumerable.Range(3, n - 3).Select(j => Between(
            [.. Enumerable.Range(0, n).Select(i => i == j ? 1.0 : i == j - 3 ? -1 : 0)], -7, j % 3 == 1 ? 7 : 6));
        var sums = needs.Select((need, period) => AtLeast(
            [.. Enumerable.Range(0, n).Select(i => i / 3 == period ? 1.0 : 0)], need));

        var answer = Solve(
            [.. squares.Select((square, i) => Enumerable.Range(0, n).Select(j => i == j ? square : 0).ToArray())],
            For(2.3, 1.7, 2.2), [.. changes, .. sums], [8, 43, 3, .. new double[n - 3]],
            [21, 57, 16, .. For(90, 120, 60)[3..]]);

        Assert.Equal(664.82045, answer.Value, 1e-9);
    }

    [Fact]
    public void Minimize_ForGenhs28_GivesThePublishedValue()
    {
        // the squares of the sums of neighbours, with x + 2y + 3z = 1 for each three
        const int Inputs = 10;
        double[] Row(int at, params double[] factors) =>
            [.. Enumerable.Range(0, Inputs).Select(j => j >= at && j < at + factors.Length ? factors[j - at] : 0)];
        double[][] hessian = [.. Enumerable.Range(0, Inputs).Select(i => Enumerable.Range(0, Inputs)
            .Select(j => i == j ? i is 0 or Inputs - 1 ? 2.0 : 4 : Math.Abs(i - j) == 1 ? 2 : 0).ToArray())];
        double[] none = [.. Enumerable.Repeat(Infinity, Inputs)];

        var threes = Enumerable.Range(0, Inputs - 2).Select(at => Exactly(Row(at, 1, 2, 3), 1));
        var answer = Solve(
            hessian, new double[Inputs], [.. threes],
            [.. none.Select(limit => -limit)], none);

        Assert.Equal(0.927173694, answer.Value, 5e-10);
    }

    private static void Solves(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper,
        double value, double[] position)
    {
        var answer = Solve(hessian, costs, constraints, lower, upper);

        Assert.Equal(value, answer.Value, 1e-14 * Math.Max(1, Math.Abs(value)));
        Assert.Equal(position, answer.Position.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-14);
    }

    private static QuadraticProgram Solve(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper) =>
        QuadraticAssert.Solves(new QuadraticCase(
            hessian, costs, [.. constraints.Select(c => new Row([.. c.Factors], c.Lower, c.Upper))], lower, upper));
}
