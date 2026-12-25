using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// The proof is the only thing between a wrong answer and the caller, so this hands it wrong ones. The search is right
/// nearly always, and would not show that a line of the proof is missing.
/// </summary>
public class ProofTests
{
    private const double Infinity = double.PositiveInfinity;

    // x^2 + y^2 - 2x - 6y with x + y at most 3. On that line y is 3 - x, and 2x^2 - 2x - 9 is lowest at x = 1/2. The
    // slopes are 2x - 2 = -1 and 2y - 6 = -1, and the price explains both
    private static readonly QuadraticCase Program = new(
        [[2, 0], [0, 2]], [-2, -6], [new Row([1, 1], -Infinity, 3)], [0, 0], [9, 9]);

    [Fact]
    public void FaultOf_ForTheLowestPoint_FindsNone() => Assert.Null(FaultOf(Program, [0.5, 2.5], [-1]));

    [Fact]
    public void FaultOf_WhenAnInputIsBeyondItsLimitByTheLastDigit_SaysSo()
    {
        // without the constraint x is 1 and y is 3, so limits of 1 and 3 are just met
        var program = Program with { Rows = [], Lower = [1, 0], Upper = [9, 3] };
        Assert.Null(FaultOf(program, [1, 3], []));

        Assert.Equal("Input 0 is beyond its limits", FaultOf(program, [Math.BitDecrement(1.0), 3], []));
        Assert.Equal("Input 1 is beyond its limits", FaultOf(program, [1, Math.BitIncrement(3.0)], []));
    }

    [Theory]
    [InlineData(1e20)]
    [InlineData(1e30)]
    [InlineData(1e300)]
    [InlineData(double.MaxValue)]
    public void FaultOf_WhenLimitsAreFar_GivesNoRoomForThem(double far)
    {
        // at 0 the terms of the slopes are 2 and 6, wherever the limits are. So a slope of -2 is no rounding
        QuadraticCase[] programs =
        [
            Program with { Upper = [far, far] },
            Program with { Lower = [-far, -far] },
            Program with { Rows = [new Row([1, 1], -far, 3)] },
        ];

        Assert.All(programs, program =>
        {
            Assert.Null(FaultOf(program, [0.5, 2.5], [-1]));
            Assert.Equal("Input 0 has a slope of -2", FaultOf(program, [0, 0], [0]));
            Assert.StartsWith("Sum 0 breaks its limit by", FaultOf(program, [1, 2.0000001], [-1]));
        });
    }

    [Fact]
    public void FaultOf_WhenANumberIsNoPlainNumber_SaysWhich()
    {
        // an input with one value can have any slope, so there only a check of the price itself can see the NaN
        var held = new QuadraticCase([[1]], [1], [new Row([1], 2, 2)], [2], [2]);
        Assert.Null(FaultOf(held, [2], [7]));
        Assert.Equal("Price 0 is NaN", FaultOf(held, [2], [double.NaN]));

        // nothing depends on this input, so any number is right, but infinity is none
        var free = new QuadraticCase([[0]], [0], [], [-Infinity], [Infinity]);
        Assert.Null(FaultOf(free, [7], []));
        Assert.StartsWith("Input 0 is ", FaultOf(free, [Infinity], []));
        Assert.Equal("Input 0 is NaN", FaultOf(free, [double.NaN], []));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void FaultOf_WhenASumIsOffItsLimit_AllowsItsRoundingAndNoMore(double size)
    {
        // x is as large as the limit lets it be. The room is (1 + 2) * 2^-52 of the terms, which are x and the limit
        var program = new QuadraticCase([[0]], [-1], [new Row([1], -Infinity, size)], [0], [Infinity]);
        var room = 3 * Math.ScaleB(1, -52) * 2 * size;

        Assert.Null(FaultOf(program, [size + 0.8 * room], [-1]));
        Assert.StartsWith("Sum 0 breaks its limit", FaultOf(program, [size + 1.2 * room], [-1]));

        // below the limit nothing is broken, but a price belongs to a limit that is met
        Assert.Null(FaultOf(program, [size - 0.8 * room], [-1]));
        Assert.Equal(
            "Sum 0 has a price, but is not on that limit", FaultOf(program, [size - 1.2 * room], [-1]));
    }

    [Fact]
    public void FaultOf_WhenTermsAreFarBelowTheirLimits_MeasuresASumByItsOwnTerms()
    {
        // x and y can be 1e9, and a last digit of that is 1e-7. But here they are near 1, where 1e-10 is far too much
        var program = new QuadraticCase(
            [[0, 0], [0, 0]], [0, 0], [new Row([1, -1], 0.5, Infinity)], [0, 0], [1e9, 1e9]);

        Assert.Null(FaultOf(program, [1, 0.5], [0]));
        Assert.StartsWith("Sum 0 breaks its limit by 1E-10", FaultOf(program, [1, 0.5 + 1e-10], [0]));
        Assert.Null(FaultOf(program, [1e9, 1e9 - 0.5 + Math.ScaleB(1, -23)], [0]));
    }

    [Fact]
    public void FaultOf_WhenAnotherInputIsSteep_MeasuresASlopeByItsOwnTerms()
    {
        // x costs 1e6 and stays at 0. The sum could pass that on to y by a price, but it is not on its limit. So the
        // slope of y^2 / 2 - y is y - 1, and only its own last digits are left
        var program = new QuadraticCase(
            [[0, 0], [0, 1]], [1e6, -1], [new Row([1, 1], -Infinity, 5)], [0, 0], [9, 9]);

        Assert.Null(FaultOf(program, [0, 1], [0]));
        Assert.StartsWith("Input 1 has a slope of 1E-10", FaultOf(program, [0, 1 + 1e-10], [0]));
    }

    [Fact]
    public void FaultOf_WhenAPriceBelongsToNoLimit_SaysSo()
    {
        // a price above 0 is for a lower limit, and this constraint has none
        Assert.Equal("Price 0 is for a limit that is not there", FaultOf(Program, [0.5, 2.5], [1]));

        // with a lower limit of 1, the sum of 3 is not on it
        var between = Program with { Rows = [new Row([1, 1], 1, 3)] };
        Assert.Equal("Sum 0 has a price, but is not on that limit", FaultOf(between, [0.5, 2.5], [1]));

        // an equality can have either sign, and then the slope shows it
        var equal = Program with { Rows = [new Row([1, 1], 3, 3)] };
        Assert.StartsWith("Input 0 has a slope of -2", FaultOf(equal, [0.5, 2.5], [1]));
        Assert.Null(FaultOf(equal, [0.5, 2.5], [-1]));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void FaultOf_WhenASlopeIsNotZero_AllowsItsRoundingAndNoMore(double size)
    {
        // the slope of x^2 / 2 - size * x is x - size. Its terms are twice the size, and the room is 3 * 2^-52 of them
        var room = 3 * Math.ScaleB(1, -52) * 2 * size;
        var program = new QuadraticCase([[1]], [-size], [], [-Infinity], [Infinity]);

        foreach (var side in new[] { -1, 1 })
        {
            Assert.Null(FaultOf(program, [size + side * 0.8 * room], []));
            Assert.StartsWith("Input 0 has a slope of", FaultOf(program, [size + side * 1.2 * room], []));
        }
    }

    [Fact]
    public void FaultOf_WhenAnInputIsHeldOnALimit_AllowsASlopeThatPushesItThere()
    {
        // x costs 1, so it stays at 0. With -1 it would go up, and only an upper limit can stop that
        var up = new QuadraticCase([[1]], [1], [], [0], [5]);
        Assert.Null(FaultOf(up, [0], []));
        Assert.StartsWith("Input 0 has a slope of -1", FaultOf(up with { Costs = [-1] }, [0], []));

        Assert.Null(FaultOf(up with { Costs = [-9] }, [5], []));
        Assert.StartsWith("Input 0 has a slope of 14", FaultOf(up with { Costs = [9] }, [5], []));

        // where both limits are the same, no slope can move it
        var held = up with { Lower = [2], Upper = [2] };
        Assert.Null(FaultOf(held, [2], []));
        Assert.Null(FaultOf(held with { Costs = [-9] }, [2], []));
    }

    [Fact]
    public void FaultOf_WhenAPriceIsWrongInItsTenthDigit_SaysSo()
    {
        foreach (var price in new[] { -1 - 1e-10, -1 + 1e-10, -0.5, 0 })
            Assert.StartsWith("Input 0 has a slope of", FaultOf(Program, [0.5, 2.5], [price]));
    }

    [Theory]
    [InlineData(2e8)]
    [InlineData(2e9)]
    public void FaultOf_WhenASmallCostHidesBesideLargeTerms_StillSeesTheSlope(double limit)
    {
        // (2x + y - z)^2 / 2 - 0.002z with x + z and y at most the limit. At [1/3, 0, 2/3] of it the square is 0, but z
        // could go on. At 2e9 the cost is 4e-13 of the terms of H x
        var program = new QuadraticCase(
            [[4, 2, -2], [2, 1, -1], [-2, -1, 1]], [0, 0, -0.002], [new Row([1, 0, 1], -Infinity, limit)],
            [0, 0, 0], [Infinity, limit, Infinity]);

        Assert.Null(FaultOf(program, [0, limit, limit], [-0.002]));

        // the square is 0.002 / 3 there, so that the slopes of x and z are met by the price
        DoubleDouble square = (DoubleDouble)0.002 / 3;
        var x = (limit - square) / 3;
        Assert.StartsWith("Input 1 has a slope of", FaultOf(program, [x, 0, limit - x], [-2 * square]));
    }

    [Fact]
    public void FaultOf_WhenInputsOf1e29Cancel_GivesThemNoRoomForIt()
    {
        // H * [7, -5, -1, 0] is 0, so any amount of that keeps H x as it is, but costs 0.0625 for each 1. The answer
        // has none, and a slope of 0.0625 is left for z where the constraint is not met. An input of 1e29 has a last
        // digit that is worth far more
        var program = new QuadraticCase(
            [[5, 7, 0, 0], [7, 10, -1, 0], [0, -1, 5, 0], [0, 0, 0, 0]], [-81.75, -114.5, 0.1875, 0.0625],
            [new Row([0, 0, -0.125, 0.125], 0, Infinity)], [-Infinity, -Infinity, -Infinity, 0],
            [Infinity, Infinity, Infinity, 16]);
        Assert.Null(FaultOf(program, [16, 0.25, 0, 0], [0.5]));

        Assert.StartsWith("Input 2 has a slope of -0.0625", FaultOf(program, With(Math.ScaleB(1, 42)), [0]));

        // (x + y - 2)^2 / 2 has slopes of 0 at (1e20 + 2, -1e20), but the 2 is lost in a double
        var flat = Unlimited(2) with { Hessian = [[1, 1], [1, 1]], Costs = [-2, -2] };
        Assert.Null(FaultOf(flat, [5, -3], []));
        Assert.Equal("Input 0 is only rounding", FaultOf(flat, [(DoubleDouble)1e20 + 2, -1e20], []));

        // 0.001 is less than the last digits of terms of 1e12, but costs of 2 have none as large
        Assert.StartsWith("Input 0 has a slope of 0.001", FaultOf(flat, [(DoubleDouble)1e12 + 2.001, -1e12], []));

        static DoubleDouble[] With(double much) =>
            [(DoubleDouble)16 + 7 * much, (DoubleDouble)0.25 - 5 * much, -much, 0];
    }

    [Fact]
    public void FaultOf_WhenHugeInputsCancelInASum_GivesThemNoRoomForIt()
    {
        // x - y = 1 costs nothing anywhere, so (1, 0) is as good as (5, 4). But 1e20 - 1e20 is 0
        var program = new QuadraticCase(
            [[0, 0], [0, 0]], [0, 0], [new Row([1, -1], 1, 1)], [-Infinity, -Infinity], [Infinity, Infinity]);

        Assert.Null(FaultOf(program, [5, 4], [0]));
        Assert.StartsWith("Sum 0 breaks its limit by 1", FaultOf(program, [1e12, 1e12], [0]));
        Assert.StartsWith("Sum 0 breaks its limit", FaultOf(program, [1e12 + 1.01, 1e12], [0]));

        // 0.0625 is less than the last digits of terms of 1e14, but not of a sum of 1
        Assert.StartsWith("Sum 0 breaks its limit by 0.0625", FaultOf(program, [1e14, 1e14 - 1.0625], [0]));

        // in pairs 1e20 + 1 - 1e20 is 1. But as a double the first goes back without the 1
        Assert.StartsWith("Sum 0 breaks its limit by 1", FaultOf(program, [(DoubleDouble)1e20 + 1, 1e20], [0]));
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(1e12)]
    [InlineData(1e20)]
    public void FaultOf_WhenHugePricesCancel_GivesThemNoRoomForIt(double huge)
    {
        // the constraint is given twice, with a factor of 2, so 2 * p and -p of the two cancel, and leave a slope of -1
        var program = Program with { Rows = [new Row([1, 1], 3, 3), new Row([2, 2], 6, 6)] };

        Assert.Null(FaultOf(program, [0.5, 2.5], [-0.5, -0.25]));
        Assert.NotNull(FaultOf(program, [0.5, 2.5], [2 * huge, -huge]));
    }

    [Fact]
    public void FaultOf_WhenPricesAreTooLargeForTheirDigits_SaysSo()
    {
        // these explain the slopes to the last digit in pairs. As doubles they go back without the -1
        var program = Program with { Rows = [new Row([1, 1], 3, 3), new Row([2, 2], 6, 6)] };

        Assert.Null(FaultOf(program, [0.5, 2.5], [2e12 - 1, -1e12]));
        foreach (var huge in new[] { 1e15, 1e18 })
        {
            DoubleDouble[] prices = [(DoubleDouble)2 * huge - 1, -huge];
            Assert.Equal("Price 0 is only rounding", FaultOf(program, [0.5, 2.5], prices));
        }
    }

    [Fact]
    public void ConflictOf_WhenLimitsAskForMoreThanInputsCanGive_NamesThem()
    {
        // x + y is at least 9, and x and y are at most 4. z is not in it
        var program = Unlimited(3) with
        {
            Rows = [new Row([0, 0, 1], 0, 5), new Row([1, 1, 0], 9, Infinity)],
            Lower = [0, 0, 0],
            Upper = [4, 4, 4],
        };

        Assert.Equal([4, 0, 1], ConflictOf(program, [0, 1], [4, 4, 0]));

        // 8 can be given, and so can anything if y has no limit
        var possible = program with { Rows = [program.Rows[0], new Row([1, 1, 0], 8, 9)] };
        Assert.Empty(ConflictOf(possible, [0, 1], [4, 4, 0]));
        Assert.Empty(ConflictOf(program with { Upper = [4, Infinity, 4] }, [0, 1], [4, 4, 0]));

        // the factor of a constraint below 0 is for its upper limit, and this one has none
        Assert.Empty(ConflictOf(program, [0, -1], [4, 4, 0]));

        // x + y at least 9 and -x - y at most 5 add up to 0 on the left. But the second has no lower limit to add
        var open = Unlimited(2) with { Rows = [new Row([1, 1], 9, Infinity), new Row([-1, -1], -Infinity, 5)] };
        Assert.Empty(ConflictOf(open, [1, 1], [4, 5]));
    }

    [Fact]
    public void ConflictOf_WhenInputsAreLarge_CountsTheirRoundingToo()
    {
        // x - y is at least 1e-12 and at most 0. Near 0 that is a conflict, and at 1e6 a last digit of x is 1e-10
        var program = Unlimited(2) with { Rows = [new Row([1, -1], 1e-12, 9), new Row([1, -1], -9, 0)] };

        Assert.Equal([2, 3], ConflictOf(program, [1, -1], [0, 0]));
        Assert.Empty(ConflictOf(program, [1, -1], [1e6, 1e6]));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ConflictOf_WhenLimitsConflictByTheirLastDigits_DoesNotCallThatOne(double size)
    {
        // x = a, y - x = b and y = a + b. The first two add up to a + b, and minus the third leaves what rounding took
        var program = Unlimited(2) with
        {
            Rows = [Exactly([1, 0], 2.2), Exactly([-1, 1], -1.9), Exactly([0, 1], 0.3)],
        };
        program = program.InUnits([size, size], [size, size, size], 1);
        double[] at = [2.2 * size, 0.3 * size];

        Assert.Empty(ConflictOf(program, [1, 1, -1], at));
        Assert.Empty(ConflictOf(program, [-1, -1, 1], at));

        // one that is off by 1e-14 of the terms is a conflict
        var last = program.Rows[2] with { Lower = 0.3 * size * (1 - 1e-13), Upper = 0.3 * size * (1 - 1e-13) };
        Assert.Equal([2, 3, 4], ConflictOf(program with { Rows = [.. program.Rows[..2], last] }, [1, 1, -1], at));
    }

    [Fact]
    public void WayDownOf_WhenTheValueFallsWithoutEnd_NamesTheInputsThatMove()
    {
        // -x - y falls along [1, 0, 1], where y and the square stand still
        var program = Unlimited(3) with { Hessian = [[0, 0, 0], [0, 2, 0], [0, 0, 0]], Costs = [-1, -1, 0] };

        Assert.Equal([0, 2], WayDownOf(program, [1, 0, 1]));
        Assert.Empty(WayDownOf(program, [-1, 0, 1])); // it rises
        Assert.Empty(WayDownOf(program, [0, 0, 1])); // it stays the same
        Assert.Empty(WayDownOf(program, [1, 1, 0])); // it bends
        Assert.Empty(WayDownOf(program with { Upper = [Infinity, Infinity, 5] }, [1, 0, 1]));
        Assert.Equal([0, 2], WayDownOf(program with { Upper = [Infinity, Infinity, 5] }, [1, 0, -1]));
    }

    [Theory]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(-1, false)]
    public void WayDownOf_WhenTheValueBendsByLastDigits_SaysThatItIsNotFlat(int digits, bool isFlat)
    {
        // (x - y)^2 / 2 is flat along [1, 1]. A last digit more or less in one entry bends it up or down there
        var last = 1 + digits * Math.ScaleB(1, -52);
        var program = Unlimited(2) with { Hessian = [[1, -1], [-1, last]], Costs = [-1, 0] };

        Assert.Equal([0, 1], WayDownOf(program, [1, 1], out var isFlatThere));
        Assert.Equal(isFlat, isFlatThere);

        // one that is no rounding is no way down, also if it is as small as 1e-12
        Assert.Empty(WayDownOf(program with { Hessian = [[1, -1], [-1, 1 + 1e-12]] }, [1, 1]));
    }

    [Fact]
    public void WayDownOf_WhenAConstraintEndsTheFall_FindsNone()
    {
        var program = Unlimited(2) with { Costs = [-1, 0], Rows = [new Row([1, -1], -Infinity, 5)] };

        Assert.Empty(WayDownOf(program, [1, 0]));
        Assert.Equal([0, 1], WayDownOf(program, [1, 1])); // the sum stays the same
        Assert.Equal([0, 1], WayDownOf(program, [1, 2])); // it goes down, where it has no limit

        // 0.1 + 0.2 - 0.3 is 3e-17 with these doubles, and that is no way to a limit
        var rounded = Unlimited(3) with { Costs = [-1, 0, 0], Rows = [new Row([0.1, 0.2, -0.3], -5, 5)] };
        Assert.Equal([0, 1, 2], WayDownOf(rounded, [1, 1, 1]));
    }

    [Fact]
    public void WayDownOf_WhenTheCostsOnlyFallByRounding_FindsNone()
    {
        // 0.1 + 0.2 - 0.3 is 3e-17 in exact arithmetic with these doubles
        var program = Unlimited(3) with { Costs = [-0.1, -0.2, 0.3] };

        Assert.Empty(WayDownOf(program, [1, 1, 1]));
        Assert.Empty(WayDownOf(program, [-1, -1, -1]));
        Assert.Equal([0, 1, 2], WayDownOf(program with { Costs = [-0.1, -0.2, 0.3 - 1e-14] }, [1, 1, 1]));
    }

    private static Row Exactly(double[] factors, double limit) => new(factors, limit, limit);

    private static QuadraticCase Unlimited(int inputs)
    {
        double[] none = [.. Enumerable.Repeat(Infinity, inputs)];
        double[][] flat = [.. Enumerable.Range(0, inputs).Select(_ => new double[inputs])];

        return new(flat, new double[inputs], [], [.. none.Select(limit => -limit)], none);
    }

    /// <summary>The proof works in units where factors are near 1, so this converts what is in the caller's.</summary>
    private static string? FaultOf(QuadraticCase program, DoubleDouble[] position, DoubleDouble[] prices)
    {
        var scaled = Scale(program);

        return Proof.FaultOf(
            scaled,
            [.. position.Select((x, j) => x / scaled.Units[j])],
            [.. prices.Select((price, i) => price * scaled.Units[program.Inputs + i])]);
    }

    private static int[] ConflictOf(QuadraticCase program, DoubleDouble[] factors, double[] at)
    {
        var scaled = Scale(program);
        DoubleDouble[] inUnits = [.. factors.Select((factor, i) => factor * scaled.Units[program.Inputs + i])];

        return Proof.ConflictOf(scaled, inUnits, [.. at.Select((x, j) => x / scaled.Units[j])])?.ToArray() ?? [];
    }

    private static int[] WayDownOf(QuadraticCase program, double[] direction) => WayDownOf(program, direction, out _);

    private static int[] WayDownOf(QuadraticCase program, double[] direction, out bool isFlat)
    {
        var scaled = Scale(program);

        DoubleDouble[] inUnits = [.. direction.Select((step, j) => step / scaled.Units[j])];

        return Proof.WayDownOf(scaled, inUnits, out isFlat)?.ToArray() ?? [];
    }

    private static ScaledProgram Scale(QuadraticCase program)
    {
        var hessian = Matrix<double>.From(program.Hessian);
        LinearConstraint[] constraints =
            [.. program.Rows.Select(row => LinearConstraint.Between(row.Factors, row.Lower, row.Upper))];
        var table = SimplexTable.Create(
            new Vector<double>(program.Inputs), constraints, program.Lower, program.Upper,
            hessian.Diagonal().AsSpan());

        return new(hessian, program.Costs, table);
    }
}
