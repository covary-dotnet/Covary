using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>Programs where a plain simplex method goes round in a circle, or rounding spoils its answer.</summary>
public class LinearProgramRoundingTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Maximize_WhenTheSteepestStepsGoInACircle_FindsTheWayOut()
    {
        // the first four inputs are Chvatal's example. Six steps in the corner (0, 0, 0, 0) lead back to the first one
        // the last input is held at 0. It and the last row only keep the method from scaling the rest
        var result = LinearProgram.Maximize(
            [10, -57, -9, -24, 1],
            [
                AtMost([0.5, -5.5, -2.5, 9, 0.1], 0),
                AtMost([0.5, -1.5, -0.5, 1, 0.5], 0),
                AtMost([1, 0, 0, 0, 1], 1),
                AtMost([4, 0.25, 1, 0.125, 8], 100)
            ],
            lower: new double[5],
            upper: [100, 100, 100, 100, 0]);

        Assert.Equal(1, result.Value, 1e-12);
        Assert.Equal([1, 0, 1, 0, 0], result.Position.AsSpan().ToArray(), new Within(1e-12));
    }

    [Theory]
    [InlineData(38, 7)]
    [InlineData(41, 7)]
    public void Minimize_WhenRoundingHidesWhichLimitsMeet_DoesNotGoRoundInACircle(int places, double expected)
    {
        // a station at one place covers some of the others. What is the least that covers them all?
        // many limits meet in each corner. Rounding of 1e-17 beside them hid that, and the steps never ended
        double[] costs = [.. Enumerable.Range(0, places).Select(j => 1.0 + 7 * j % 5)];
        var covered = Enumerable.Range(0, places).Select(i => AtLeast(
            [.. Enumerable.Range(0, places).Select(j => i == j || (i * i + j * j + i * j) % 19 < 3 ? 1.0 : 0)], 1));

        // the expected values come from HiGHS
        Assert.Equal(
            expected, LinearProgram.Minimize(costs, [.. covered], lower: new double[places]).Value, 1e-12);
    }

    [Theory]
    [InlineData(1e-9, 1e9)]
    [InlineData(1e9, 1e-9)]
    [InlineData(1e-100, 1e100)]
    [InlineData(1e100, 1e100)]
    public void Maximize_WhenTheUnitsChange_FindsTheSamePlan(double unitOfX, double unitOfHours)
    {
        // the factory, with x counted in another unit, and the hours of the third machine too
        var factory = LinearProgram.Maximize(
            [3 * unitOfX, 5],
            [
                AtMost([unitOfX, 0], 4),
                AtMost([0, 2], 12),
                AtMost([3 * unitOfX * unitOfHours, 2 * unitOfHours], 18 * unitOfHours)
            ],
            lower: [0, 0]);

        Assert.Equal(36, factory.Value, 1e-12);
        Assert.Equal(2, factory.Position[0] * unitOfX, 1e-12);
        Assert.Equal(6, factory.Position[1], 1e-12);
        Assert.Equal(1, factory.ShadowPrices[2] * unitOfHours, 1e-12);
    }

    [Theory]
    [InlineData(1e9)]
    [InlineData(1e12)]
    [InlineData(1e300)]
    public void Maximize_WhenNoLimitIsWrittenAsALargeNumber_FindsTheSamePlan(double large)
    {
        var factory = LinearProgram.Maximize(
            [3, 5],
            [Between([1, 0], -large, 4), AtMost([0, 2], 12), Between([3, 2], -large, 18)],
            lower: [-large, -large],
            upper: [large, large]);

        Assert.Equal([2, 6], factory.Position.AsSpan().ToArray(), new Within(1e-12));
    }

    [Theory]
    [InlineData(1e12)]
    [InlineData(1e15)]
    [InlineData(1e30)]
    public void Minimize_WhenManyPlansCostTheSame_DoesNotEndOnALimitThatMeansNone(double large)
    {
        // every point of the line x + 2y = 3.3 is as cheap. Beside 1e30, the 3.3 is lost
        var result = LinearProgram.Minimize(
            [1, 2], [AtLeast([1, 2], 3.3)], lower: [-large, -large], upper: [large, large]);

        Assert.Equal(3.3, result.Value, 1e-12);
    }

    [Theory]
    [InlineData(1e3)]
    [InlineData(1e6)]
    [InlineData(1e7)]
    [InlineData(1e8)]
    public void Minimize_WhenFactorsAreFarApart_GoesOnToTheLowestValue(double large)
    {
        // the cost is large * x, and the first constraint says that it is at least 2 - y. So y = 1 and the cost is 1
        // at x = 2 / large the slope of y is about 1 / large^2, which once counted as 0
        var result = LinearProgram.Minimize(
            [large, 0], [AtLeast([large, 1], 2), AtLeast([1, large], 1)], lower: [0, 0], upper: [1, 1]);

        Assert.Equal(1, result.Value, 1e-12);
        Assert.Equal(1, result.Position[1]);
        Assert.Equal([1, 0], result.ShadowPrices.AsSpan().ToArray(), new Within(1e-12));
    }

    [Fact]
    public void Maximize_WhenALimitIsMetSlowly_StillEndsOnIt()
    {
        // 1e8x + 2y <= 2, so y is at most 1. On the way there, x = (2 - 2y) / 1e8 comes down to 0 so slowly that it
        // seemed to stand still
        var result = LinearProgram.Maximize([1, 1], [AtMost([1e8, 2], 2), AtMost([1, -1e8], 0)], lower: [0, 0]);

        Assert.Equal(1, result.Value, 1e-12);
        Assert.Equal([0, 1], result.Position.AsSpan().ToArray(), new Within(1e-12));

        // without that limit there is no end
        var error = Assert.Throws<CalculationException>(
            () => LinearProgram.Maximize([1, 1], [AtMost([1, -1e8], 0)], lower: [0, 0]));
        Assert.StartsWith("The value can rise without end", error.Message);
    }

    [Fact]
    public void Minimize_WhenFactorsAreFarApart_KeepsTheSmallOnes()
    {
        // z is at most 1e7 * (x + y) - 1, and x + 7e7y at most 1, so z is highest at (1, 0). Once it had no end
        var highest = LinearProgram.Maximize(
            [0, 0, 1],
            [AtMost([5, 1, -1e7], 0), AtLeast([1e7, 1e7, -1], 1), AtMost([1, 7e7, 0], 1)],
            lower: [0, 0, 0]);
        Assert.Equal(1e7 - 1, highest.Value, 1e-6);

        // y is at least 1e8x, and 5e8y + 3e8z at most x. So all three are 0
        var zero = LinearProgram.Minimize(
            [2, 0, -7e8], [AtMost([1e8, -1, 0], 0), AtMost([-1, 5e8, 3e8], 0)], lower: [0, 0, 0]);
        Assert.Equal(0, zero.Value, 1e-12);

        // the first minus the second is -2x, at most 0. So x is at least 0, and there y = 2
        var positive = LinearProgram.Minimize(
            [7e6, 8], [AtMost([3, 5e6], 1e7), Exactly([5, 5e6], 1e7)], lower: [-5, -20], upper: [5, 20]);
        Assert.Equal(16, positive.Value, 1e-3);
    }

    [Fact]
    public void Minimize_WhenManyPlansCostTheSame_IsNotStoppedByRounding()
    {
        // the cost is 3 times the first sum, which is at least 1
        var three = LinearProgram.Minimize(
            [0, 1.5, 4.2], [AtLeast([0, 0.5, 1.4], 1), AtLeast([0.3, 0, 5.4], 1)], lower: [0, 0, 0]);
        Assert.Equal(3, three.Value, 1e-12);

        // and here a tenth of the first sum
        var tenth = LinearProgram.Minimize(
            [0, 0.31, 0.5, 0], [AtLeast([0, 3.1, 5, 0], 73), AtLeast([5.1, 0, 5.7, 1], 32)], lower: new double[4]);
        Assert.Equal(7.3, tenth.Value, 1e-12);

        // 120 times the second sum is at least 120, and y = 10 alone keeps all three
        var both = LinearProgram.Minimize(
            [120, 12, 0.1, 10],
            [AtLeast([0.1, 0, 0, 1], 0), AtLeast([1, 0.1, 0, 0], 1), AtLeast([0, 0.1, 0.1, 0], 1)],
            lower: new double[4]);
        Assert.Equal(120, both.Value, 1e-10);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void Minimize_WhenTheCostIsAMultipleOfAConstraint_AlwaysFindsTheValue(int largestPower)
    {
        // the first sum is at least what it is at x, so no plan costs less than price times that. The others hold at x
        // too, so x costs just that. Each input and constraint has a unit from 10^-largestPower to 10^largestPower
        var random = new Random(1);
        double Unit() => Math.Pow(10, random.Next(-largestPower, largestPower + 1));
        double Factor() => random.Next(3) == 0 ? 0 : Math.Round(9 * random.NextDouble(), 1) + 0.1;
        for (var trial = 0; trial < 1000; trial++)
        {
            var inputs = random.Next(2, 6);
            double[] units = [.. Enumerable.Range(0, inputs).Select(_ => Unit())];
            double[] x = [.. units.Select(unit => random.Next(1, 9) / unit)];
            var rows = Enumerable.Range(0, random.Next(2, 6))
                .Select(_ => Unit())
                .Select(unit => Vector<double>.Create(inputs, j => Factor() * units[j] * unit))
                .ToArray();
            var price = random.Next(1, 30) / 10.0;
            var limits = rows.Select((row, i) => row.Dot(Vector<double>.From(x)) * (i == 0 ? 1 : random.NextDouble()));

            var result = LinearProgram.Minimize(
                (price * rows[0]).AsSpan(),
                [.. rows.Zip(limits, (row, limit) => AtLeast(row.AsSpan(), limit))],
                lower: new double[inputs]);

            var expected = price * rows[0].Dot(Vector<double>.From(x));
            Assert.Equal(expected, result.Value, 1e-12 * expected);
        }
    }

    [Fact]
    public void ShadowPrices_WhenALimitDoesNotMatter_AreExactly0()
    {
        // -7x + 8y is (8e5y - 7e5x) / 1e5, so only the second limit matters. The first once got a price of 1e-21
        var result = LinearProgram.Minimize(
            [-7, 8], [AtMost([-1e5, 1], -1), AtMost([7e5, -8e5], 0)], lower: [0, 0], upper: [1, 1]);

        Assert.Equal(0, result.ShadowPrices[0]);
        Assert.Equal(-1e-5, result.ShadowPrices[1], 1e-18);
    }

    [Fact]
    public void Maximize_WhenRoundingLeavesTooFewDigits_ThrowsRatherThanGiveAWrongValue()
    {
        // 1e7 times the first is 3e14x + 1e7y >= 600000010000000, so the second leaves x + y <= 3, and y is highest at
        // (2, 1). But the limits have only 16 digits, and 3.106 came out
        AssertTooMuchRounding(AtLeast([3e7, 1], 60000001), AtMost([300000000000001, 10000001], 600000010000003));

        // 1e6 times the first leaves x <= 3 for the second, and y is highest at (3, 3). It seemed to have no end
        AssertTooMuchRounding(AtLeast([-6e6, 6000001], 3), AtMost([-5999999999999, 6000001e6], 3000003));

        // the first again, with a third input that costs a lot and is not needed. That must not hide the lost digits
        AssertTooMuchRounding(
            AtLeast([3e7, 1, 0], 60000001),
            AtMost([300000000000001, 10000001, 0], 600000010000003),
            AtMost([0, 1, -1], 1000));

        static void AssertTooMuchRounding(params LinearConstraint[] constraints)
        {
            double[] gains = [0, 1, -1e5];
            var inputs = constraints[0].Factors.Length;
            var error = Assert.Throws<CalculationException>(
                () => LinearProgram.Maximize(gains.AsSpan(0, inputs), constraints, lower: new double[inputs]));
            Assert.Contains("rounding became too large", error.Message);
        }
    }

    [Theory]
    [InlineData(-20, true)]
    [InlineData(-32, true)] // the constraints agree to 9 digits
    [InlineData(-35, false)] // 10 digits
    [InlineData(-38, false)]
    public void Maximize_WhenTwoConstraintsAgreeToManyDigits_ThrowsOnlyIfTheValueIsUncertain(int power, bool isFound)
    {
        // the second less the first is d * x <= 2d, so x is at most 2. The terms that make up that 2 are about 12 / d,
        // and rounding is 1e-16 of them. It passes 1e-5 of the value at d = 6e-11, or 2^-34
        var d = Math.Pow(2, power);
        LinearProgram Solve() => LinearProgram.Maximize(
            [1, 0], [AtLeast([1, 1], 3), AtMost([1 + d, 1], 3 + 2 * d)], lower: [0, 0]);

        if (isFound) Assert.Equal(2, Solve().Value, 1e-5);
        else Assert.Contains("rounding became too large", Assert.Throws<CalculationException>(Solve).Message);
    }

    [Theory]
    [InlineData(1e5, 0)]
    [InlineData(1e14, 3)]
    public void Maximize_WhenEveryConstraintHasALargeFactor_ThrowsOnlyBeyondTheLimit(double large, int expected)
    {
        // the answer x is chosen first, as in the large plan below. The large factors are in different columns, so no
        // units bring them together
        const int n = 30;
        var random = new Random(2);
        var refused = 0;
        for (var trial = 0; trial < 3; trial++)
        {
            var a = Matrix<double>.Create(n, n, (_, _) => random.Next(1, 100) * (random.Next(2) == 0 ? 0.1 : -0.1));
            for (var i = 0; i < n; i++) a[i, random.Next(n)] *= large;
            var x = Vector<double>.Create(n, _ => random.Next(3) == 0 ? 0 : random.Next(1, 100) / 10.0);
            var y = Vector<double>.Create(n, _ => random.Next(3) == 0 ? 0 : random.Next(1, 100) / 10.0);
            var limits = a * x;
            var gains = a.Transpose() * y;
            double[] lessGains = [.. Enumerable.Range(0, n).Select(j => gains[j] - (x[j] > 0 ? 0 : 1))];
            LinearConstraint[] constraints =
                [.. Enumerable.Range(0, n).Select(i => AtMost(a.Row(i), limits[i] + (y[i] > 0 ? 0 : 1)))];

            try
            {
                var plan = LinearProgram.Maximize(lessGains, constraints, lower: new double[n]);
                Assert.Equal(1, plan.Value / gains.Dot(x), 1e-9);
            }
            catch (CalculationException error)
            {
                Assert.Contains("rounding became too large", error.Message);
                refused++;
            }
        }

        Assert.Equal(expected, refused);
    }

    [Fact]
    public void Minimize_WhenRoundingMakesAProgramLookImpossible_DoesNotSayThatItIs()
    {
        // 10.916 by exact fractions
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [18, 16, 12],
            [
                Exactly([0, -6e-5, 0], -1.2e-7),
                Exactly([-0.09, 8e-6, 0], -0.053999984),
                AtMost([-1e-6, 1, 0], 0.0019994),
                AtMost([8_000_000, 0.0003, 900_000], 4_806_300.0000006),
                Exactly([0.02, 0.0002, -0.006], 0.0119584)
            ],
            lower: [0, 0, 0],
            upper: [10_000, 10_000, 10_000]));

        Assert.StartsWith("No answer was found", error.Message);
    }

    [Fact]
    public void Minimize_WhenRoundingPassesALimit_EndsOnIt()
    {
        // a mixture of three, with at most 1/3 of the first and of the second. So it has 1/3 of each
        // rounding took one of them to 0.33333333333333337
        const double third = 1 / 3.0;
        var mix = LinearProgram.Minimize(
            [4.73, 4.69, 6.37],
            [Exactly([1, 1, 1], 1), AtLeast([0.066, 0.73, 0.481], 0.4256666666666667)],
            lower: [0, 0, 0],
            upper: [third, third, Infinity]);

        Assert.Equal([third, third, third], mix.Position.AsSpan().ToArray(), new Within(1e-15));
        Assert.True(mix.Position[0] <= third);
        Assert.True(mix.Position[1] <= third);
    }

    [Fact]
    public void Minimize_WhenEveryBalanceOfANetworkIsWritten_FindsTheCheapestFlow()
    {
        // seven pipes between six places, and what each place sends out or takes in. The last row follows from the rest
        // pipes 0, 3 and 4 have to carry it all: 3 takes 3.02, 4 takes 8.58, and 0 the other 3.81
        // pipe 1 ends at 4.4e-16, and by itself in the last row that must not count as a broken balance
        var network = LinearProgram.Minimize(
            [2.54, 5.06, 9.44, 9.78, 5.54, 6.06, 6.14],
            [
                Exactly([1, 1, 0, 0, 0, 0, -1], 3.81),
                Exactly([0, 0, 1, -1, 0, -1, 0], -3.02),
                Exactly([-1, 0, 0, 1, 1, 0, 0], 7.79),
                Exactly([0, 0, -1, 0, 0, 0, 0], 0),
                Exactly([0, 0, 0, 0, -1, 1, 0], -8.58),
                Exactly([0, -1, 0, 0, 0, 0, 1], 0)
            ],
            lower: new double[7]);

        Assert.Equal([3.81, 0, 0, 3.02, 8.58, 0, 0], network.Position.AsSpan().ToArray(), new Within(1e-14));
    }

    [Fact]
    public void Minimize_WhenOneRuleIsWrittenInKilogramsAndInPounds_KeepsBoth()
    {
        // 50.44 kg is 111.201165 lb, so the two rows are the same to 8 digits, and the cost is right to about 5
        // exact fractions give 90.61692. A table with the rounding of every step gave 41.94, with z below 0
        double[] kilograms = [0.61, 9.73, 7.98];
        double[] pounds = [1.3448198, 21.4509781, 17.5928885];

        var mix = LinearProgram.Minimize(
            [8.19, 7.64, 2.65],
            [AtMost(kilograms, 50.44), AtLeast(pounds, 111.201165), AtMost([1, 1, 1], 100)],
            lower: [0, 0, 0]);

        Assert.Equal(90.61692, mix.Value, 1e-3);
        Assert.All(mix.Position.AsSpan().ToArray(), x => Assert.True(x >= 0));
        Assert.True(Vector<double>.From(kilograms).Dot(mix.Position) <= 50.44 + 1e-9);
        Assert.True(Vector<double>.From(pounds).Dot(mix.Position) >= 111.201165 - 1e-9);
    }

    [Fact]
    public void Minimize_WhenTwentyWholeRowsDependOnEachOther_FindsTheAnswer()
    {
        // each row at most 0, and shares that add up to 1. Rounding once made this look impossible
        // exact fractions give -265/66
        double[][] rows =
        [
            [1, -2, -1, -1, -2, -6, -4, 5, -3, 2, 5, 5, 1, 2, 2, 6, 7, -5, 4, 6],
            [-3, -3, 2, -1, -4, -6, 0, 5, -4, -1, 6, 1, 2, -3, 0, 9, -2, -2, -1, 3],
            [-4, 7, 2, 1, -5, 0, -6, -1, -6, 2, -5, 8, -6, -2, 9, 0, 1, 4, 4, 8],
            [2, 1, -10, 1, -1, 1, 0, 0, 4, -1, -6, 4, -7, 5, 3, -2, 6, 1, 6, 4],
            [5, -6, -9, 0, 3, 1, 7, -1, 8, -4, -1, -7, 0, 7, -7, -2, 1, -2, 1, -5],
            [3, -1, 2, 0, -1, -3, -2, -3, -4, 1, 2, -3, 2, 8, -1, 0, 3, -4, 5, 3],
            [-1, -3, 6, -2, 1, -5, -3, 7, -3, 3, 10, 3, 7, -6, -1, 7, 2, -5, -4, 0],
            [2, -2, 10, -8, -2, -6, -12, 6, -10, 2, -2, 14, 4, -2, 6, 0, 6, 0, 4, 4],
            [-1, 2, -7, 2, 1, 4, 3, 0, 6, -1, -4, 1, -5, -2, 1, -2, 0, 3, -1, -1],
            [0, 2, 6, 0, 0, -2, -5, 0, -5, 4, 4, 2, 3, 0, 2, 1, 3, -3, 1, 3],
            [2, -6, 1, -7, -3, -1, 1, 0, -2, -8, -11, 2, -1, 2, -1, -4, -6, 7, 2, -4],
            [6, -7, 13, -12, -2, -7, -11, 3, -12, -2, -6, 10, 7, 4, 2, -4, 3, 1, 6, 0],
            [4, 3, -2, 1, 3, 4, -2, -5, 2, 2, -5, 0, -2, 6, 1, -8, 5, 0, 4, 0],
            [5, -3, 0, -2, 3, -3, -4, 3, 0, 3, 4, 3, 4, 4, -1, 0, 9, -6, 3, 1],
            [-1, -2, 11, -6, -5, -5, -6, 1, -11, -2, -3, 5, 3, -1, 3, 1, -4, 3, 2, 2],
            [-4, 3, -1, 3, -3, -5, -4, 6, -3, 5, 9, 6, -1, -4, 5, 10, 6, -5, 1, 9],
            [-2, 6, 3, 3, 1, 6, 1, -7, 0, 1, -4, -4, -2, -1, 1, -6, -5, 4, -2, -2],
            [-4, 4, 3, 3, -5, -2, -1, -3, -6, 1, 2, -2, -2, 1, 3, 4, -3, 0, 2, 6],
            [-3, 2, -6, 0, -3, 1, 0, 3, 2, -2, -6, 7, -7, -4, 5, 1, 0, 5, 1, 3],
            [-4, 2, -1, 3, -3, -1, 2, 0, -1, 0, 3, -2, -2, -2, 1, 5, -3, 0, -1, 3]
        ];
        double[] ones = [.. Enumerable.Repeat(1.0, 20)];

        var result = LinearProgram.Minimize(
            [-5, 3, -3, 5, 2, -4, 0, 4, -5, 5, -3, -4, 5, -4, -1, -4, 0, -3, 0, 1],
            [.. rows.Select(row => AtMost(row, 0)), Exactly(ones, 1)],
            lower: new double[20]);

        Assert.Equal(-265 / 66.0, result.Value, 1e-12);
    }

    [Fact]
    public void Maximize_WhenThePlanIsLarge_FindsTheAnswerItWasMadeFrom()
    {
        // choose an answer x and prices y first, and make a program that has them. Take
        //     limits = A * x, plus room to spare where y is 0
        //     gains  = A^T * y, less something where x is 0
        // then any other plan z has gains . z <= y . (A * z) <= y . limits = gains . x, so nothing beats x
        const int inputs = 60;
        const int machines = 40;
        var random = new Random(1);
        var a = Matrix<double>.Create(machines, inputs, (_, _) => random.Next(1, 100));
        var x = Vector<double>.Create(inputs, j => j < 20 ? random.Next(1, 50) : 0);
        var y = Vector<double>.Create(machines, i => i < 20 ? random.Next(1, 50) : 0);
        var limits = a * x;
        var gains = a.Transpose() * y;

        var result = LinearProgram.Maximize(
            [.. Enumerable.Range(0, inputs).Select(j => gains[j] - (x[j] > 0 ? 0 : random.Next(1, 500)))],
            [.. Enumerable.Range(0, machines)
                .Select(i => AtMost(a.Row(i), limits[i] + (y[i] > 0 ? 0 : random.Next(1, 500))))],
            lower: new double[inputs]);

        Assert.Equal(gains.Dot(x), result.Value, 1e-8);
        Assert.Equal(x.AsSpan().ToArray(), result.Position.AsSpan().ToArray(), new Within(1e-9));
        Assert.Equal(y.AsSpan().ToArray(), result.ShadowPrices.AsSpan().ToArray(), new Within(1e-9));
    }

    [Fact]
    public void Minimize_WhenSixtyRowsDependOnEachOther_FindsAnAnswerThatKeepsThem()
    {
        // every row is a mixture of 20, and each of the 20 is 0 for equal shares of all the inputs
        // so equal shares are one plan, and the best is not dearer
        const int n = 60;
        var random = new Random(1);
        var mixtures = Matrix<double>.Create(n, 20, (_, _) => random.Next(-2, 3));
        var basis = Matrix<double>.Create(20, n, (_, _) => random.Next(-2, 3));
        for (var i = 0; i < 20; i++)
        {
            basis[i, n - 1] -= basis.Row(i).ToArray().Sum();
        }

        var rows = mixtures * basis;
        double[] costs = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-5, 6))];
        double[] ones = [.. Enumerable.Repeat(1.0, n)];

        var result = LinearProgram.Minimize(
            costs, [.. Enumerable.Range(0, n).Select(i => AtMost(rows.Row(i), 0)), Exactly(ones, 1)], new double[n]);

        Assert.True(result.Value <= costs.Average());
        Assert.All((rows * result.Position).AsSpan().ToArray(), sum => Assert.True(sum <= 1e-12));
        Assert.Equal(1, Vector<double>.From(ones).Dot(result.Position), 1e-12);
    }

    [Fact]
    public void Minimize_WhenASumIsBesideItsLimitByRounding_DoesNotGoRoundInACircle()
    {
        // stations again, at random. Two of the 80 places have one, and four can have none
        // writing the table again is not enough here, because the sums of the new one are rounded too
        var random = new Random(90667);
        LinearConstraint[] covered =
        [
            .. Enumerable.Range(0, 80).Select(i => AtLeast(
                [.. Enumerable.Range(0, 80).Select(j => i == j || random.Next(5) == 0 ? 1.0 : 0)], 1))
        ];
        double[] ones = [.. covered.Select(_ => 1.0)];
        var (lower, upper) = (new double[80], ones.ToArray());
        foreach (var place in (int[])[24, 62]) lower[place] = 1;
        foreach (var place in (int[])[43, 46, 49, 56]) upper[place] = 0;

        // the expected value comes from HiGHS
        Assert.Equal(6.1769911424505, LinearProgram.Minimize(ones, covered, lower, upper).Value, 1e-10);
    }

    [Fact]
    public void Minimize_WhenRoundingLeavesASlopeInAConflict_StillNamesIt()
    {
        // x - y >= 3 and 4y - x >= 3 add up to 3y >= 6, but the fourth says that 5y <= -7
        // the slope of a constraint that does not matter came out as 1e-17, not 0
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [0, 0],
            [AtLeast([-1, -1], 2), AtLeast([2, -2], 6), AtLeast([-1, 4], 3), AtMost([0, 5], -7), AtMost([2, 4], -8)],
            lower: []));

        Assert.StartsWith("These cannot all be true at once", error.Message);
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyParallel_FindsTheAnswer()
    {
        // the first two say that 6x is at least 7y and at most 7y, so x = 7t and y = 6t. In the third,
        // 257 * 7t - 300 * 6t = -t, so t = 4
        var result = LinearProgram.Minimize(
            [1, 0], [AtLeast([240, -280], 0), AtLeast([-210, 245], 0), Exactly([257, -300], -4)], lower: [0, 0]);

        Assert.Equal([28, 24], result.Position.AsSpan().ToArray(), new Within(1e-11));
    }

    [Fact]
    public void Minimize_WhenAnUpperLimitIsNearlyParallelToALowerOne_FindsTheAnswer()
    {
        // the second less the first is d * (x + y) <= d, so x + y is at most 1. By the third, 2z >= 10 - 4x - 10y, so
        // the cost is at least 10 - 9x - 5y = 10 - 9(x + y) + 4y, which is at least 1. It is 1 at (1, 0, 3)
        var d = Math.Pow(2, -13);
        var result = LinearProgram.Minimize(
            [-5, 5, 2],
            [AtLeast([-3, 4, 1], 0), AtMost([-3 + d, 4 + d, 1], d), AtMost([-2, -5, -1], -5)],
            lower: [0, 0, 0],
            upper: [5, 5, 5]);

        Assert.Equal([1, 0, 3], result.Position.AsSpan().ToArray(), new Within(1e-9));
        Assert.Equal(1, result.Value, 1e-9);
    }

    [Theory]
    [InlineData(1e-9, true)]
    [InlineData(3e-12, true)]
    [InlineData(1e-13, false)]
    public void Minimize_WhenTwoLimitsMissEachOtherByALittle_IsAConflictBeyondRounding(double gap, bool isConflict)
    {
        // the second says that 3 * (x + y) is at most 3, less the gap
        LinearProgram Solve() => LinearProgram.Minimize(
            [1, 2], [AtLeast([1, 1], 1), AtMost([3, 3], 3 * (1 - gap))], lower: [0, 0]);

        if (isConflict)
        {
            var error = Assert.Throws<CalculationException>(Solve);
            Assert.StartsWith("These cannot all be true at once: constraints[0], [1]", error.Message);
        }
        else
        {
            Assert.Equal([1, 0], Solve().Position.AsSpan().ToArray(), new Within(1e-12));
        }
    }

    [Fact]
    public void Minimize_WhenConstraintsMissEachOtherByTheirLastDigits_SaysSo()
    {
        // 1e7 times the first is 9999990000000 * (x + y) >= 59999950000000. The second is y less than 59999940000000,
        // so y would be at least 1e7, but then its sum is far too large
        AssertConflict(() => LinearProgram.Minimize(
            [1, 1],
            [AtLeast([999999, 999999], 5999995), Exactly([9999990000000, 9999989999999], 59999940000000)],
            lower: [0, 0]));

        // with z at most 5, the last gives x <= 1.9999975, then the second z <= 4.67, and then the last x < 0
        AssertConflict(() => LinearProgram.Maximize(
            [-6, -9e7],
            [AtLeast([6, -4e7], -199999988), AtLeast([4e6, -30], 7999850), AtLeast([-4e5, 3e6], 14200001)],
            lower: [0, 0],
            upper: [2, 5]));

        static void AssertConflict(Func<LinearProgram> solve) => Assert.StartsWith(
            "These cannot all be true at once", Assert.Throws<CalculationException>(solve).Message);
    }

    [Theory]
    [InlineData(1e14)]
    [InlineData(1e15)]
    public void Minimize_WhenTheLastDigitOfAFactorDecides_DoesNotSayThatThereIsAConflict(double large)
    {
        // large * (x - y) + x >= 1 with x <= y holds at (1, 1)
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [1, 0], [AtMost([1, -1], 0), AtLeast([large + 1, -large], 1)], lower: [0, 0]));

        Assert.Contains("rounding became too large", error.Message);
    }

    [Fact]
    public void Minimize_WhenOneRowHasTinyAndHugeFactors_ThrowsRatherThanBreakALimit()
    {
        // -4089.964 by exact fractions. The table loses it, and its position breaks the second row by 1e-6
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [9, -1, -1],
            [
                AtMost([-9000, 10, -7e-6], 863.972),
                Exactly([0, -800_000, -0.0005], -72_000_002),
                AtMost([2e-6, 0, -80], -319_999.999999992),
                AtLeast([0, 0, -5e-6], -0.02)
            ],
            lower: [0, 0, 0],
            upper: [10_000, 10_000, 10_000]));

        Assert.StartsWith("No answer was found", error.Message);
    }

    [Fact]
    public void Minimize_WhenACostIsTinyBesideAnother_DoesNotTakeItForRounding()
    {
        // z has no upper limit and a cost of -1e-6, so the value falls for ever. Beside 1e15 that is hard to see, and
        // -2e9 is where the search stops
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [4, 1, -1e-6, 1e15],
            [AtMost([-3e6, 0, -3, 0.1], -45), AtLeast([2, 8e7, 0, 1], 0)],
            lower: [double.NegativeInfinity, 0, 0, 0],
            upper: [6, 10, double.PositiveInfinity, double.PositiveInfinity]));

        Assert.Contains("rounding became too large", error.Message);
    }

    /// <summary>Equal if the difference is at most the tolerance.</summary>
    private sealed class Within(double tolerance) : IEqualityComparer<double>
    {
        public bool Equals(double a, double b) => Math.Abs(a - b) <= tolerance;

        public int GetHashCode(double value) => 0;
    }
}
