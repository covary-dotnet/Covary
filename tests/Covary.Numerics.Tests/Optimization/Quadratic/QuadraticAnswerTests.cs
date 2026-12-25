using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using QuickCheck;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>What a caller is promised of an answer that comes back.</summary>
public class QuadraticAnswerTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_ForTwoSquaresAndALine_GivesPositionValueAndPrice()
    {
        // the point of the line x + 2y = 10 that is closest to (1, 2). The way there is along (1, 2), as that is at a
        // right angle to the line: (1 + t) + 2 * (2 + 2t) = 10 at t = 1
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[2, 0], [0, 2]]), [-2, -4], [Exactly([1, 2], 10)], lower: []);

        Assert.Equal([2, 4], program.Position.ToArray());

        // (x - 1)^2 + (y - 2)^2 is 5 there, and the program leaves out 1 + 4. The derivatives (2, 4) are 2 times (1, 2)
        Assert.Equal(0, program.Value);
        Assert.Equal([2], program.ShadowPrices.ToArray());
    }

    [Fact]
    public void ShadowPrices_WhenALimitMovesALittle_SayWhatTheValueDoes()
    {
        // the price is the derivative of the lowest value in the limit. Move each limit by a thousandth both ways. Half
        // of the change is that derivative times a thousandth, as the value is a square there, and its curve cancels
        double[] limits = [0.07, 0.6];
        var (at, prices) = Solve(0, 0);
        for (var k = 0; k < 2; k++)
        {
            const double step = 1.0 / 1024;
            var (above, _) = Solve(k, step);
            var (below, _) = Solve(k, -step);
            Assert.Equal(prices[k], (above - below) / (2 * step), 1e-12);
            Assert.InRange(at, Math.Min(above, below), Math.Max(above, below));
        }

        (double Value, double[] Prices) Solve(int moved, double by)
        {
            var program = QuadraticProgram.Minimize(
                Matrix<double>.From([[0.08, 0.012, 0.004], [0.012, 0.045, 0.008], [0.004, 0.008, 0.02]]), [0, 0, 0],
                [AtLeast([0.12, 0.08, 0.06], limits[0] + (moved == 0 ? by : 0)),
                    AtMost([0, 0, 1], limits[1] + (moved == 1 ? by : 0)), Exactly([1, 1, 1], 1)],
                lower: [0, 0, 0]);
            return (program.Value, program.ShadowPrices.ToArray());
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Position_WhenAnInputEndsOnItsLimit_IsNotBeyondItByADigit(double size)
    {
        // limits such as 0.1 and 0.7 are not exact in doubles, and the sums below make them again with another last
        // digit. Each input is cheapest beyond one of its limits, and one of them has to give way for the sum
        double[] limits = [0.1 * size, 0.7 * size, 0.3 * size, 1.1 * size / 3];
        foreach (var free in Enumerable.Range(0, 4))
        {
            var others = limits.Where((_, i) => i != free).Sum();
            var program = new QuadraticCase(
                Diagonal(1, 2, 3, 4),
                [.. limits.Select((limit, i) => i == free ? 0 : -9 * limit)],
                [new Row([1, 1, 1, 1], limits.Sum(), limits.Sum()), new Row([3, 1, 7, 0.1], -Infinity, 20 * size)],
                new double[4], limits);

            var answer = QuadraticAssert.Solves(program);
            for (var i = 0; i < 4; i++) Assert.True(answer.Position[i] <= limits[i], $"{answer.Position[i]:R}");

            // the same with a minus, where they end on their lower limits
            QuadraticAssert.Solves(program with
            {
                Costs = [.. program.Costs.Select(cost => -cost + 0)],
                Rows = [new Row([1, 1, 1, 1], -limits.Sum(), -limits.Sum())],
                Lower = [.. limits.Select(limit => -limit)],
                Upper = new double[4],
            });
        }
    }

    [Fact]
    public void ShadowPrices_WhenALimitDoesNotMatter_AreExactlyZero()
    {
        // (x - 2.25)^2 + (y - 1.75)^2 is lowest where x + y is 4, so a limit of 4 is met, and holds nothing back. The
        // other is far off
        Row[] rows = [new Row([1, 1], -Infinity, 4), new Row([1, 1], 4, Infinity), new Row([1, 1], 4, 4)];
        foreach (var row in rows)
        {
            var program = new QuadraticCase(
                Diagonal(2, 2), [-4.5, -3.5], [row, new Row([1, 0], -Infinity, 3)], [0, 0], [9, 9]);

            var answer = QuadraticAssert.Solves(program);

            Assert.Equal([2.25, 1.75], answer.Position.ToArray());
            Assert.Equal([0, 0], answer.ShadowPrices.ToArray());
        }
    }

    [Fact]
    public void Minimize_WhenManyPositionsAreAsLow_GivesOneOfThem()
    {
        // (x + y + z - 6)^2 is 0 on a whole plane
        var program = new QuadraticCase(
            [[2, 2, 2], [2, 2, 2], [2, 2, 2]], [-12, -12, -12], [new Row([1, -1, 0], 0, Infinity)],
            [0, 0, 0], [5, 5, 5]);

        var answer = QuadraticAssert.Solves(program);

        Assert.Equal(6, answer.Position.ToArray().Sum(), 1e-14);
        Assert.Equal(-36, answer.Value, 1e-13);
    }

    [Fact]
    public void Minimize_WhenManyLimitsMeetInOnePoint_DoesNotGoRoundInCircles()
    {
        // 12 limits through (1, 1, 1), which is the only point that keeps them all
        double[][] ways = [[1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1], [2, 1, 0], [1, 2, 3]];
        Row[] rows = [.. ways.SelectMany(way => new[]
        {
            new Row(way, way.Sum(), Infinity), new Row(way, -Infinity, way.Sum()),
        })];

        foreach (var costs in new double[][] { [0, 0, 0], [-1, -1, -1], [5, -3, 1], [1e-9, 1e9, 0] })
        {
            var answer = QuadraticAssert.Solves(
                new([[2, 1, 0], [1, 2, 1], [0, 1, 1]], costs, rows, [0, 0, 0], [9, 9, 9]));
            Assert.Equal([1, 1, 1], answer.Position.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-14);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenPricesCancelBetweenNearlyEqualConstraints_KeepsBothLimitsAndTheValue(double unit)
    {
        // y = 0 and y + d * x = d meet at (1, 0). x^2 / 2 + y^2 / 2 - 3x has the derivatives (-2, 0) there. The
        // second price has to be -2 / d to explain the first, and the first price the same with a plus
        foreach (var d in new[] { 1e-3, 1e-6, 1e-9, 1e-11 })
        {
            var program = new QuadraticCase(
                Diagonal(1, 1), [-3 * unit, 0],
                [new Row([0, 1], 0, 0), new Row([d, 1], d * unit, d * unit)],
                [-Infinity, -Infinity], [Infinity, Infinity]);

            var answer = QuadraticAssert.Solves(program);

            // all the numbers of the two constraints are exact but for their last digit, and d divides that
            Assert.Equal(unit, answer.Position[0], 1e-15 / d * unit);
            Assert.Equal(2 / d * unit, answer.ShadowPrices[0], 1e-14 / d / d * unit);
            Assert.Equal(-2 / d * unit, answer.ShadowPrices[1], 1e-14 / d / d * unit);
            Assert.Equal(-2.5 * unit * unit, answer.Value, 1e-14 / d * unit * unit);
        }
    }

    [Theory]
    [InlineData(1e-9)]
    [InlineData(1)]
    [InlineData(1e9)]
    public void Minimize_WhenOneInputIsCountedInAnotherUnit_GivesTheSameAnswer(double unit)
    {
        // the unit is a power of 2 near this one, so nothing but the unit changes
        var power = Math.ScaleB(1, (int)Math.Round(Math.Log2(unit)));
        var program = new QuadraticCase(
            [[4, 2, 0], [2, 3, 1], [0, 1, 2]], [-9, -4, -7],
            [new Row([1, 1, 1], -Infinity, 2.5), new Row([1, -1, 0], 0.25, Infinity)], [0, 0, 0], [9, 9, 9]);
        var expected = ExactAnswer.Of(program);

        for (var i = 0; i < 3; i++)
        {
            double[] units = [1, 1, 1];
            units[i] = power;
            foreach (var rowUnits in new double[][] { [1, 1], [power, 1], [1 / power, power] })
            {
                var other = program.InUnits(units, rowUnits, 1 / power);
                var answer = QuadraticAssert.Solves(other, ExactAnswer.Of(other));
                Assert.Equal(expected.Value, answer.Value * power, 1e-13);
                for (var j = 0; j < 3; j++) Assert.Equal(expected.Position[j], answer.Position[j] / units[j], 1e-12);
                for (var k = 0; k < 2; k++)
                    Assert.Equal(expected.Prices[k], answer.ShadowPrices[k] * rowUnits[k] * power, 1e-11);
            }
        }
    }

    [Theory]
    [InlineData(4)]
    [InlineData(20)]
    [InlineData(34)]
    public void Minimize_WhenAllInputsHoldALargeConstant_KeepsWhatIsBesideIt(int power)
    {
        // the closest point of x + y <= b to (a + 1.5, a + 2.25), where x and y are at least a = 2^power
        var a = Math.ScaleB(1, power);
        var program = new QuadraticCase(
            Diagonal(1, 1), [-(a + 1.5), -(a + 2.25)], [new Row([1, 1], -Infinity, 2 * a + 2.75)],
            [a, a], [a + 9, a + 9]);

        // 1.5 + 2.25 is 1 too much, and each gives up a half
        var answer = QuadraticAssert.Solves(program, ExactAnswer.Of(program));
        Assert.Equal([a + 1, a + 1.75], answer.Position.ToArray());
        Assert.Equal([-0.5], answer.ShadowPrices.ToArray());
    }

    [Theory]
    [InlineData(2)]
    [InlineData(2e3)]
    [InlineData(2e7)]
    public void Minimize_WhenACostIsTinyBesideTermsThatCancel_StillLowersIt(double size)
    {
        // the squares are (2x + y - z)^2 / 2, which is 0 wherever z = 2x + y. The cost of -0.002 on z then decides, so
        // z is as large as the limits let it
        var program = new QuadraticCase(
            [[4, 2, -2], [2, 1, -1], [-2, -1, 1]], [0, 0, -0.002], [new Row([1, 0, 1], -Infinity, size)],
            [0, 0, 0], [Infinity, size, Infinity]);

        var answer = QuadraticAssert.Solves(program, ExactAnswer.Of(program));
        Assert.Equal([0, size, size], answer.Position.ToArray());
        Assert.Equal(-0.002 * size, answer.Value, 1e-14 * size);
        Assert.Equal(-0.002, answer.ShadowPrices[0], 1e-15);
    }

    [Fact]
    public void Minimize_WhenTheOrderChanges_GivesTheSameValue()
    {
        var program = new QuadraticCase(
            [[5, 1, 0, 2], [1, 3, 1, 0], [0, 1, 4, 1], [2, 0, 1, 6]], [-7, -3, -9, 2],
            [new Row([1, 1, 1, 1], 2, 2), new Row([3, 1, 0, 2], -Infinity, 3), new Row([0, 1, 5, 1], -Infinity, 6)],
            [0, 0, 0, -1], [9, 9, 9, 9]);
        var expected = ExactAnswer.Of(program);

        int[][] orders = [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]];
        foreach (var inputs in orders)
            foreach (var rows in new int[][] { [0, 1, 2], [2, 1, 0], [1, 2, 0] })
            {
                var other = program.Reorder(inputs, rows);
                var answer = QuadraticAssert.Solves(other, ExactAnswer.Of(other));
                Assert.Equal(expected.Value, answer.Value, 1e-13);
                for (var i = 0; i < 4; i++) Assert.Equal(expected.Position[inputs[i]], answer.Position[i], 1e-13);
                for (var k = 0; k < 3; k++) Assert.Equal(expected.Prices[rows[k]], answer.ShadowPrices[k], 1e-12);
            }
    }

    [Fact]
    public void Minimize_ForSmallPrograms_AgreesWithTryingEverySetOfLimitsInFractions()
    {
        foreach (var program in SmallQuadratic.Any.Sample(80, 1))
        {
            var expected = ExactAnswer.Of(program);
            if (expected.Verdict == Verdict.Lowest) QuadraticAssert.Solves(program, expected);
            else if (expected.Verdict == Verdict.Impossible) QuadraticAssert.IsImpossible(program);
            else QuadraticAssert.IsEndless(program);
        }
    }

    [Fact]
    public void Minimize_ForFlowsBetweenPlaces_FindsTheLowest()
    {
        // one equality follows from the others, but for its last digit. A few in a million of these are refused, so
        // this is no rule for the night
        foreach (var program in RealProgram.Flows.Sample(100, 1))
            QuadraticAssert.IsLowestToElevenDigits(program, reach: 1000);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(30)]
    [InlineData(50)]
    public void Minimize_ForALargerProgram_FindsTheAnswerItWasMadeFrom(int inputs)
    {
        // fractions are too slow here, so the lowest point and the prices come first, and the costs follow from them
        var random = new Random(inputs);
        var bends = inputs + 3;
        var root = Enumerable.Range(0, bends).Select(_ => Whole(3)).ToArray();
        double[][] hessian = [.. Enumerable.Range(0, inputs).Select(i => Enumerable.Range(0, inputs)
            .Select(j => root.Sum(row => row[i] * row[j]) + (i == j ? 1 : 0)).ToArray())];
        double[] x = [.. Enumerable.Range(0, inputs).Select(_ => Math.Max(0, random.Next(-8, 16)) / 4.0)];
        double[] prices = [.. Enumerable.Range(0, inputs / 3).Select(_ => random.Next(-4, 1) / 2.0)];
        Row[] rows = [.. prices.Select(_ =>
        {
            var factors = Whole(8);
            return new Row(factors, -Infinity, factors.Zip(x, (factor, value) => factor * value).Sum());
        })];
        double[] costs = [.. x.Select((value, i) => (value == 0 ? random.Next(0, 3) : 0)
            + rows.Select((row, k) => prices[k] * row.Factors[i]).Sum()
            - hessian[i].Zip(x, (bend, other) => bend * other).Sum())];

        var program = new QuadraticCase(
            hessian, costs, rows, new double[inputs], [.. x.Select(_ => 9.0)]);
        QuadraticAssert.IsLowestToElevenDigits(
            program, reach: 9, OptimalityJudge.ValueAt(program, x).ToDouble());

        var answer = program.Minimize();
        Assert.Equal(x, answer.Position.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-11);
        Assert.Equal(prices, answer.ShadowPrices.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-10);

        double[] Whole(int most) => [.. Enumerable.Range(0, inputs).Select(_ => (double)random.Next(-most, most + 1))];
    }

    private static double[][] Diagonal(params double[] bends) =>
        [.. bends.Select((bend, i) => bends.Select((_, j) => i == j ? bend : 0).ToArray())];
}
