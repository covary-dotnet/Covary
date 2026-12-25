namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Fits of least squares, as 2 F^T F and -2 F^T b, where a column of F is a mix of others. Many positions are as low
/// then. The costs are sums over the rows, and rounding leaves a last digit of a fall from one to the next.
/// </summary>
public class QuadraticLeastSquaresTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WithAColumnForAllAndOneForEachHalf_FindsTheLowest()
    {
        // 1000 rows. The first column is 1 in each, and the others are 1 in one half each
        var program = Free(
            [[2000, 1000, 1000], [1000, 1000, 0], [1000, 0, 1000]],
            [-6853.700000000013, -2712.179999999994, -4141.519999999999]);

        Assert.Equal(-12254.0541314, QuadraticAssert.Solves(program).Value, 1e-7);
    }

    [Fact]
    public void Minimize_WithTheSameLengthInTwoUnits_FindsTheLowest()
    {
        // in cm and in inches
        var program = Free(
            [[197643.98, 77812.59055118114], [77812.59055118114, 30634.878169756295]],
            [-74018.51399999994, -29141.147244094485]);

        Assert.Equal(-13860.1246918, QuadraticAssert.Solves(program).Value, 1e-7);
    }

    [Theory]
    [InlineData(1e-15, false)]
    [InlineData(1e-14, false)]
    [InlineData(1e-9, true)]
    public void Minimize_WhenTheValueFallsAlongALevelWay_IsEndlessOnlyBeyondTheRounding(double fall, bool isEndless)
    {
        // (x + y)^2 / 2 - x - y, and one of the two costs more by a little. Adding up the costs can leave 1e-14 of them
        var program = Free([[1, 1], [1, 1]], [-1, -1 - fall]);

        if (isEndless) QuadraticAssert.IsEndless(program);
        else Assert.Equal(-0.5, QuadraticAssert.Solves(program).Value, 1e-13);
    }

    [Fact]
    public void Minimize_WhenOnlyTheValueIsLarge_IsStoppedByASmallCost()
    {
        // (x + y - 2e9)^2 / 2, and x costs 0.002 more. That is 1e-12 of the slopes there, but all of what there is
        // along x = -y. So y takes all of it
        var program = new QuadraticCase(
            [[1, 1], [1, 1]], [-2e9 + 0.002, -2e9], [], [0, 0], [Infinity, Infinity]);

        Assert.Equal([0, 2e9], QuadraticAssert.Solves(program).Position.ToArray());
    }

    private static QuadraticCase Free(double[][] hessian, double[] costs) => new(
        hessian, costs, [], [.. costs.Select(_ => -Infinity)], [.. costs.Select(_ => Infinity)]);
}
