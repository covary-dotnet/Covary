namespace Covary.Numerics.Tests.Optimization.Quadratic;

public class QuadraticGapTests
{
    // x^2 + y^2 - 2x - 5y with x + y at most 2 is lowest at (1/4, 7/4), with the value -6.125 and a price of -1.5. For
    // inputs of up to 9, the terms are 9 * (2 + 9 * 2) + 9 * (5 + 9 * 2) = 387
    private static readonly QuadraticCase Program = new(
        [[2, 0], [0, 2]], [-2, -5], [new Row([1, 1], double.NegativeInfinity, 2)], [0, 0], [9, 9]);

    [Fact]
    public void Of_ForTheLowestPointAndItsPrices_IsZero() =>
        Assert.Equal(0, QuadraticGap.Of(Program, [0.25, 1.75], [-1.5], reach: 9));

    [Theory]
    [InlineData(0, 2, -1)]
    [InlineData(1, 1, 0)]
    [InlineData(0.25, 1.75, -1.4)]
    [InlineData(0.2501, 1.7499, -1.5)]
    public void Of_ForAnyOtherPositionOrPrice_IsAtLeastWhatTheValueCanFall(double x, double y, double price)
    {
        var above = OptimalityJudge.ValueAt(Program, [x, y]).ToDouble() + 6.125;

        var gap = 387 * QuadraticGap.Of(Program, [x, y], [price], reach: 9);

        Assert.True(gap > 0 && gap >= above, $"{gap} for a value that is {above} too high");
    }

    [Fact]
    public void Of_WhenAnInputHasNoLimit_LetsItGoAsFarAsReach()
    {
        // -x falls without end. From 0 to a reach of 5 that is 5, and so are the terms
        var program = new QuadraticCase([[0]], [-1], [], [0], [double.PositiveInfinity]);

        Assert.Equal(1, QuadraticGap.Of(program, [0], [], reach: 5));
    }
}
