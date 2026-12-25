namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>A judge that accepts a wrong answer is worse than none, so this hands it answers that are wrong.</summary>
public class OptimalityJudgeTests
{
    private const double Infinity = double.PositiveInfinity;

    // x^2 + y^2 - 2x - 5y with x + y at most 2. On that line y is 2 - x, and 2x^2 - x - 6 is lowest at x = 1/4. The
    // derivative of y is 2 * 1.75 - 5 = -1.5, and the price explains it
    private static readonly QuadraticCase Program = new(
        [[2, 0], [0, 2]], [-2, -5], [new Row([1, 1], -Infinity, 2)], [0, 0], [9, 9]);
    private static readonly double[] Lowest = [0.25, 1.75];

    [Fact]
    public void FaultOf_ForTheLowestPoint_FindsNone() =>
        Assert.Null(OptimalityJudge.FaultOf(Program, Lowest, -6.125, [-1.5]));

    [Fact]
    public void FaultOf_WhenAnInputIsBeyondItsLimitByTheLastDigit_SaysSo()
    {
        // without the constraint x is 1 and y is 2.5, so limits of 1 and 2.5 are just met
        var program = Program with { Rows = [], Lower = [1, 0], Upper = [9, 2.5] };
        Assert.Null(OptimalityJudge.FaultOf(program, [1, 2.5], -7.25, []));

        Assert.Contains(
            "beyond its limits", OptimalityJudge.FaultOf(program, [Math.BitDecrement(1.0), 2.5], -7.25, []));
        Assert.Contains("beyond its limits", OptimalityJudge.FaultOf(program, [1, Math.BitIncrement(2.5)], -7.25, []));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void FaultOf_WhenAConstraintIsBroken_AllowsItsRoundingAndNoMore(double size)
    {
        // x is as large as the limit lets it be. The room is (1 + 3) * 2^-52 of the terms, which are x and the limit
        var program = new QuadraticCase([[0]], [-1], [new Row([1], -Infinity, size)], [0], [Infinity]);
        var room = 4 * Math.ScaleB(1, -52) * 2 * size;

        Assert.Null(FaultAt(size + 0.9 * room));
        Assert.Contains("breaks its limit", FaultAt(size + 1.2 * room));

        // below the limit nothing is broken, but a price belongs to a limit that is met
        Assert.Null(FaultAt(size - 0.9 * room));
        Assert.Contains("off its limit", FaultAt(size - 1.2 * room));

        string? FaultAt(double x) => OptimalityJudge.FaultOf(program, [x], -x, [-1]);
    }

    [Fact]
    public void FaultOf_WhenAPriceBelongsToNoLimit_SaysSo()
    {
        // a price above 0 is for a lower limit, and this constraint has none
        Assert.Contains("a limit that it has not", OptimalityJudge.FaultOf(Program, Lowest, -6.125, [1.5]));

        // with a lower limit of 1, the sum of 2 is not on it
        var between = Program with { Rows = [new Row([1, 1], 1, 2)] };
        Assert.Contains("off its limit", OptimalityJudge.FaultOf(between, Lowest, -6.125, [1.5]));

        // an equality can have either sign, and then the derivative shows it
        var equal = Program with { Rows = [new Row([1, 1], 2, 2)] };
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(equal, Lowest, -6.125, [1.5]));
        Assert.Null(OptimalityJudge.FaultOf(equal, Lowest, -6.125, [-1.5]));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void FaultOf_WhenADerivativeIsNotZero_AllowsItsRoundingAndNoMore(double size)
    {
        // the derivative of x^2 / 2 - size * x is x - size. Its terms are twice the size, and the room is
        // 4 * 2^-52 of them
        var room = 4 * Math.ScaleB(1, -52) * 2 * size;
        var program = new QuadraticCase([[1]], [-size], [], [-Infinity], [Infinity]);

        foreach (var side in new[] { -1, 1 })
        {
            Assert.Null(FaultAt(size + side * 0.9 * room));
            Assert.Contains("its derivative is", FaultAt(size + side * 1.2 * room));
        }

        string? FaultAt(double x) => OptimalityJudge.FaultOf(program, [x], x * (x / 2 - size), []);
    }

    [Fact]
    public void FaultOf_WhenAnInputIsHeldOnALimit_AllowsADerivativeThatPushesItThere()
    {
        // x costs 1, so it stays at 0. The other way round it would go up, and only an upper limit can stop that
        var up = new QuadraticCase([[1]], [1], [], [0], [5]);
        Assert.Null(OptimalityJudge.FaultOf(up, [0], 0, []));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(up with { Costs = [-1] }, [0], 0, []));

        var down = up with { Costs = [-9] };
        Assert.Null(OptimalityJudge.FaultOf(down, [5], -32.5, []));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(down with { Costs = [9] }, [5], 57.5, []));

        // where both limits are the same, no derivative can move it
        var held = up with { Lower = [2], Upper = [2] };
        Assert.Null(OptimalityJudge.FaultOf(held, [2], 4, []));
        Assert.Null(OptimalityJudge.FaultOf(held with { Costs = [-9] }, [2], -16, []));
    }

    [Fact]
    public void FaultOf_WhenAPriceIsWrong_SaysSoAlthoughTheValueIsRight()
    {
        foreach (var price in new[] { -1.5 - 1e-10, -1.5 + 1e-10, -0.75, 0 })
            Assert.Contains("its derivative is", OptimalityJudge.FaultOf(Program, Lowest, -6.125, [price]));

        // the price of the first row, given to the second
        var two = Program with { Rows = [.. Program.Rows, new Row([1, 0], -Infinity, 0.25)] };
        Assert.Null(OptimalityJudge.FaultOf(two, Lowest, -6.125, [-1.5, 0]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(two, Lowest, -6.125, [0, -1.5]));
    }

    [Fact]
    public void FaultOf_WhenASmallCostHidesBesideLargeTerms_StillSeesTheDerivative()
    {
        // (2x + y - z)^2 / 2 - 0.002z with x + z and y at most 2e8. At [6.7e7, 0, 1.3e8] the square is nearly 0, but z
        // could go on. The terms of H x are 2.7e8 there, and 0.002 is 7e-12 of them
        var program = new QuadraticCase(
            [[4, 2, -2], [2, 1, -1], [-2, -1, 1]], [0, 0, -0.002], [new Row([1, 0, 1], -Infinity, 2e8)],
            [0, 0, 0], [Infinity, 2e8, Infinity]);

        Assert.Null(OptimalityJudge.FaultOf(program, [0, 2e8, 2e8], -400000, [-0.002]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(
            program, [66666666.66644445, 0, 133333333.33355555], -266666.66666688886, [-0.0013333518505096436]));

        // at 2e9 it is 4e-13 of the terms
        var larger = program with { Rows = [new Row([1, 0, 1], -Infinity, 2e9)], Upper = [Infinity, 2e9, Infinity] };
        Assert.Null(OptimalityJudge.FaultOf(larger, [0, 2e9, 2e9], -4000000, [-0.002]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(
            larger, [666666666.66644445, 0, 1333333333.33355555], -2666666.6666668886, [-0.0013333335185209644]));
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(1e12)]
    [InlineData(1e20)]
    public void FaultOf_WhenPricesAreHugeAndCancel_GivesThemNoRoomForIt(double huge)
    {
        // the constraint is given twice, with a factor of 2, so 2 * p and -p of the two cancel. A derivative that is
        // off by 1e-9 of these prices is far too much, although it is less than their last digit at 1e20
        var program = Program with { Rows = [new Row([1, 1], 2, 2), new Row([2, 2], 4, 4)] };
        Assert.Null(OptimalityJudge.FaultOf(program, Lowest, -6.125, [-0.5, -0.5]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(program, Lowest, -6.125, [2 * huge, -huge]));

        // the largest price that the derivatives ask for is 1.5, and 100 times that still has its own last digits
        Assert.Null(OptimalityJudge.FaultOf(program, Lowest, -6.125, [126.5, -64]));
    }

    [Fact]
    public void FaultOf_WhenPricesHaveToBeHuge_KnowsItFromARightAnswer()
    {
        // y >= 0 and y + d * x <= d meet at (1, 0). The derivatives of (x - 3)^2 / 2 + (y - 0.1)^2 / 2
        // are -2 and -0.1 there.
        // Only -2 / d for the second explains the first of them, and the other then has to cancel it
        const double d = 1e-9;
        var program = new QuadraticCase(
            [[1, 0], [0, 1]], [-3, -0.1], [new Row([0, 1], 0, Infinity), new Row([d, 1], -Infinity, d)],
            [-9, -9], [9, 9]);
        double[] prices = [2 / d - 0.1, -2 / d];
        var known = new OptimalityJudge.Known([1, 0], prices);

        Assert.Null(OptimalityJudge.FaultOf(program, [1, 0], -2.5, prices, known));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(
            program, [1, 0], -2.5, [prices[0] * (1 + 1e-13), prices[1]], known));
    }

    [Fact]
    public void FaultOf_WhenEqualitiesPassACostOn_KnowsWhatTheirPricesHaveToBe()
    {
        // only z costs something. Its price passes over y to x, so the first two prices are for costs of 0
        var program = new QuadraticCase(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [0, 0, 0.7],
            [new Row([3, 0, 0], 3, 3), new Row([-0.9, 1.1, 0], 0.2, 0.2), new Row([0, -1.3, 1.7], 0.4, 0.4)],
            [0, 0, 0], [9, 9, 9]);
        var last = 0.7 / 1.7;
        var middle = 1.3 * last / 1.1;
        var first = 0.9 * middle / 3;

        foreach (var digits in new[] { -2, 0, 2 })
            Assert.Null(FaultWith(first * (1 + digits * Math.ScaleB(1, -52))));
        Assert.Contains("its derivative is", FaultWith(first * (1 + 1e-14)));

        string? FaultWith(double price) =>
            OptimalityJudge.FaultOf(program, [1, 1, 1], 0.7, [price, middle, last]);
    }

    [Fact]
    public void FaultOf_WhenPricesPassOnACostThatNothingNeeds_AllowsTheirLastDigit()
    {
        // x = y / 100 and y = z. All prices 0 are right, as z is on its limit and its cost of 1 holds it there. Prices
        // of -1 and -0.01 pass that cost on to x, which is as right, but 100 * 0.01 is 1 + 2e-17 in fractions
        var program = new QuadraticCase(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [0, 0, 1],
            [new Row([100, -100, 0], 0, 0), new Row([0, -1, 1], -0.1, -0.1)], [0, 0, 0], [9, 9, 9]);

        Assert.Null(OptimalityJudge.FaultOf(program, [0.1, 0.1, 0], 0, [0, 0]));
        var passing = program with { Rows = [.. program.Rows, new Row([1, 0, 0], 0.1, 0.1)] };
        Assert.Null(OptimalityJudge.FaultOf(passing, [0.1, 0.1, 0], 0, [0.01, -1, -1]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(
            passing, [0.1, 0.1, 0], 0, [0.01 * (1 + 1e-14), -1, -1]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(
            passing, [0.1, 0.1, 0], 0, [1e18 * (1 + 1e-10), -1e20, -1e20]));
    }

    [Fact]
    public void FaultOf_WhenDerivativesAreTiny_AllowsPricesThatBelongToThePosition()
    {
        // 1e9 of cash pays 0.06 * 1e9, and that double is 2e-9 less than 6e7. So exactly 4.4e-8 of the first asset is
        // right, with prices near 1e-8, and all in cash is as right to the rounding, with prices of 0
        var program = new QuadraticCase(
            [[0.0343, 0.0195, 0], [0.0195, 0.035, 0], [0, 0, 1e-26]], [0, 0, 0],
            [new Row([1, 1, 1], 1e9, 1e9), new Row([0.11, -0.02, 0.06], 6e7, Infinity)], [0, 0, 0], [1e9, 1e9, 1e9]);
        var exact = ExactAnswer.Of(program);
        var known = new OptimalityJudge.Known(exact.Position, exact.Prices);
        double[] cash = [0, 0, 1e9];

        Assert.InRange(exact.Position[0], 4e-8, 5e-8);
        foreach (var right in new[] { null, known, new OptimalityJudge.Known(cash, [0, 0]) })
            Assert.Null(OptimalityJudge.FaultOf(program, exact.Position, exact.Value, exact.Prices, right));
        Assert.Null(OptimalityJudge.FaultOf(
            program with { Hessian = [program.Hessian[0], program.Hessian[1], [0, 0, 0]] }, cash, 0, [0, 0]));

        // the prices of one with the position of the other are wrong: by those prices the first asset is worth buying
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(program, cash, 5e-9, exact.Prices, known));
    }

    [Fact]
    public void FaultOf_WhenAnswersAreHugeAndWrong_FindsTheFaultOfEach()
    {
        // each of these is large, so that its own last digits would cover what is wrong with it. The squares are
        // (x + y)^2 / 2, so (1e29, -1e29) leaves derivatives of -2 that are nothing beside 1e29
        var flat = new QuadraticCase(
            [[1, 1], [1, 1]], [-2, -2], [new Row([1, -1], -Infinity, 9)], [-Infinity, -Infinity], [Infinity, Infinity]);
        Assert.Null(OptimalityJudge.FaultOf(flat, [1, 1], -2, [0]));
        Assert.Contains("hide every", OptimalityJudge.FaultOf(flat, [-1e29, 1e29], 0, [0]));
        Assert.Contains("hide every", OptimalityJudge.FaultOf(flat, [-1e15, 1e15], 0, [0]));

        // a limit that is broken by 1e12, beside inputs of 1e29, with and without a square
        var sum = new QuadraticCase(
            [[0, 0], [0, 0]], [0, 0], [new Row([1, 1], 1, 1)], [-Infinity, -Infinity], [Infinity, Infinity]);
        Assert.Contains("hide the limits", OptimalityJudge.FaultOf(sum, [1e29, 1e12 - 1e29], 0, [0]));

        // a price on a limit that is 1e12 away, and an input beyond its limit by the last digit of 1e29
        var least = sum with { Rows = [new Row([1, 1], 1, Infinity)] };
        Assert.Contains("hide the limits", OptimalityJudge.FaultOf(least, [1e29, 1e12], 0, [1]));
        var beyond = sum with { Rows = [], Upper = [1e29, 1e29] };
        Assert.Contains("beyond its limits", OptimalityJudge.FaultOf(beyond, [Math.BitIncrement(1e29), 0], 0, []));

        // prices of 1e27 that cancel to 8 where 1 is left, and the value of another position
        var twice = sum with { Costs = [1, 1], Rows = [new Row([1, 1], 1, 1), new Row([2, 2], 2, 2)] };
        Assert.Null(OptimalityJudge.FaultOf(twice, [0.5, 0.5], 1, [1, 0]));
        Assert.Contains("its derivative is", OptimalityJudge.FaultOf(twice, [0.5, 0.5], 1, [2e27, -1e27]));
        Assert.Contains("the value is", OptimalityJudge.FaultOf(twice, [0.5, 0.5], 1e27, [1, 0]));
    }

    [Fact]
    public void FaultOf_WhenThePositionIsHuge_GivesItNoRoomForIt()
    {
        // x - y = 1 costs nothing anywhere, so (1, 0) is as good as (5, 4). But 1e20 - 1e20 is 0
        var program = new QuadraticCase(
            [[0, 0], [0, 0]], [0, 0], [new Row([1, -1], 1, 1)], [-Infinity, -Infinity], [Infinity, Infinity]);
        var known = new OptimalityJudge.Known([1, 0], [0]);

        Assert.Null(OptimalityJudge.FaultOf(program, [5, 4], 0, [0], known));
        Assert.Contains("hide the limits", OptimalityJudge.FaultOf(program, [1e20, 1e20], 0, [0], known));
        Assert.Contains("hide the limits", OptimalityJudge.FaultOf(program, [1e13 + 1.01, 1e13], 0, [0], known));
        Assert.Contains("breaks its limit", OptimalityJudge.FaultOf(program, [1e6 + 1.01, 1e6], 0, [0], known));
    }

    [Fact]
    public void FaultOf_WhenTheValueIsOfAnotherPosition_SaysSo()
    {
        Assert.Contains("the value is", OptimalityJudge.FaultOf(Program, Lowest, -6.125 + 1e-12, [-1.5]));
        Assert.Contains("the value is", OptimalityJudge.FaultOf(Program, Lowest, 6.125, [-1.5]));
        Assert.Null(OptimalityJudge.FaultOf(Program, Lowest, -6.125 + 1e-14, [-1.5]));

        // the two halves differ, and the value is that of their mean
        var halves = new QuadraticCase(
            [[1, 0.5 + 1e-6], [0.5 - 3e-6, 1]], [-1, -1], [new Row([1, -1], 0, 0)], [0, 0], [9, 9]);
        var x = 2 / (3 - 2e-6);
        Assert.Null(OptimalityJudge.FaultOf(halves, [x, x], -x, [0]));
        Assert.Contains("the value is", OptimalityJudge.FaultOf(halves, [x, x], -x * (1 + 1e-6), [0]));
    }

    [Fact]
    public void FaultOf_WhenANumberIsNoPlainNumber_SaysWhich()
    {
        Assert.Equal("NaN came back", OptimalityJudge.FaultOf(Program, [double.NaN, 1], -6.125, [-1.5]));
        Assert.Equal("NaN came back", OptimalityJudge.FaultOf(Program, Lowest, double.NaN, [-1.5]));
        Assert.Contains("came back", OptimalityJudge.FaultOf(Program, Lowest, -6.125, [-Infinity]));
        Assert.Equal("-0 came back", OptimalityJudge.FaultOf(Program, [-0.0, 2], -6, [-1.5]));
        Assert.Equal("-0 came back", OptimalityJudge.FaultOf(Program, Lowest, -6.125, [-0.0]));
        Assert.Equal("1 inputs came back", OptimalityJudge.FaultOf(Program, [1], -6.125, [-1.5]));
        Assert.Equal("0 shadow prices came back", OptimalityJudge.FaultOf(Program, Lowest, -6.125, []));
    }
}
