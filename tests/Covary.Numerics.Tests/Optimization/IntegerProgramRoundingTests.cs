using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>Programs where rounding decides whether a whole position is allowed, and why there is none.</summary>
public class IntegerProgramRoundingTests
{
    private const double Infinity = double.PositiveInfinity;

    [Theory]
    [InlineData(5)]
    [InlineData(1000)]
    [InlineData(1e14)]
    public void Minimize_WhenFactorsAreSmallOrHuge_AgreesWithTryingEveryPosition(double largest)
    {
        // the numbers are whole, and every sum is below 2^53 = 9e15, so the sums of this test are exact. Each limit is
        // the sum at some position, or 1 beside it
        var random = new Random(1);
        var answers = 0;
        for (var trial = 0; trial < 200; trial++)
        {
            var inputs = random.Next(1, 4);
            double[] Row() => [.. Enumerable.Range(0, inputs).Select(_ => Math.Round(Draw(random, largest)))];
            var x0 = Enumerable.Range(0, inputs).Select(_ => (double)random.Next(0, 4)).ToArray();
            var costs = Row();
            LinearConstraint[] constraints =
            [
                .. Enumerable.Range(0, random.Next(1, 5)).Select(_ =>
                {
                    var row = Row();
                    var limit = Sum(row, x0) + random.Next(-1, 2);
                    return random.Next(5) switch
                    {
                        0 => Exactly(row, limit),
                        1 or 2 => AtLeast(row, limit),
                        _ => AtMost(row, limit)
                    };
                })
            ];
            double[] lower = new double[inputs], upper = [.. x0.Select(_ => 3.0)];

            var values = Positions(inputs).Where(x => Keeps(constraints, x)).Select(x => Sum(costs, x)).ToArray();
            if (values.Length == 0)
            {
                var error = Assert.Throws<CalculationException>(
                    () => IntegerProgram.Minimize(costs, constraints, lower, upper));
                if (largest > 1e9) continue; // rounding can be the reason too

                var withFractions = Record.Exception(() => LinearProgram.Minimize(costs, constraints, lower, upper));
                Assert.Contains(withFractions is null ? "has a fraction" : "cannot all be true", error.Message);
                continue;
            }

            var program = IntegerProgram.Minimize(costs, constraints, lower, upper);
            Assert.Equal(values.Min(), program.Value);
            Assert.True(Keeps(constraints, program.Position.AsSpan().ToArray()));
            answers++;
        }

        Assert.InRange(answers, 60, 180);
    }

    [Theory]
    [InlineData(5)]
    [InlineData(1000)]
    public void Minimize_WhenOneInputIsAFraction_AgreesWithSolvingForItAtEveryPosition(double largest)
    {
        // whole x, and any y from 0 to 3. At one x, a * x + b * y <= limit is a limit on y alone, and the best y is at
        // an end of what they all leave
        var random = new Random(1);
        var answers = 0;
        for (var trial = 0; trial < 200; trial++)
        {
            var inputs = random.Next(1, 4);
            double[] Row() => [.. Enumerable.Range(0, inputs + 1).Select(_ => Math.Round(Draw(random, largest)))];
            var costs = Row();
            var rows = Enumerable.Range(0, random.Next(1, 5)).Select(_ => Row()).ToArray();
            double[] limits = [.. rows.Select(row => Math.Round(Draw(random, 2 * largest)))];

            var best = Infinity;
            foreach (var x in Positions(inputs))
            {
                var (least, most) = (0.0, 3.0);
                foreach (var (row, limit) in rows.Zip(limits))
                {
                    var (b, rest) = (row[^1], limit - Sum(row, x));
                    if (b > 0) most = Math.Min(most, rest / b);
                    else if (b < 0) least = Math.Max(least, rest / b);
                    else if (rest < 0) most = -1;
                }

                if (least <= most) best = Math.Min(best, Sum(costs, x) + costs[^1] * (costs[^1] > 0 ? least : most));
            }

            IntegerProgram Solve() => IntegerProgram.Minimize(
                costs,
                [.. rows.Zip(limits, (row, limit) => AtMost(row, limit))],
                lower: new double[inputs + 1],
                upper: [.. costs.Select(_ => 3.0)],
                fractional: [inputs]);
            if (best == Infinity)
            {
                Assert.DoesNotContain("rounding", Assert.Throws<CalculationException>(Solve).Message);
                continue;
            }

            Assert.Equal(best, Solve().Value, 1e-12 * largest);
            answers++;
        }

        Assert.InRange(answers, 60, 180);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(100)]
    public void Minimize_WhenALargeSumMissesItsLimitBy1_DoesNotTakeThePosition(double unit)
    {
        // only (1, 2) keeps the second constraint, and there the first sum is 1161901579, which is 1 too large
        // in pounds rather than pence, it is 0.01 too large
        double[] costs = [691113854, 661573121], sum = [50714093 / unit, 555593743 / unit];
        double[] other = [349060210 / unit, 10277 / unit];
        var (limit, otherSum) = (1161901578 / unit, 349080764 / unit);
        AssertFails("has a fraction", () => IntegerProgram.Minimize(
            costs, [AtMost(sum, limit), Exactly(other, otherSum)], lower: [0, 0], upper: [3, 3]));

        // a fraction that can only add to the sum does not help
        AssertFails("has a fraction", () => IntegerProgram.Minimize(
            [.. costs, 1],
            [AtMost([.. sum, 1], limit), Exactly([.. other, 0], otherSum)],
            lower: [0, 0, 0],
            upper: [3, 3, 1],
            fractional: [2]));

        // and with a limit that is 1 higher, (1, 2) is allowed
        var program = IntegerProgram.Minimize(
            costs, [AtMost(sum, 1161901579 / unit), Exactly(other, otherSum)], lower: [0, 0], upper: [3, 3]);
        Assert.Equal([1, 2], program.Position.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenTheCheapestWholePositionMissesALimit_GoesOnToTheNext()
    {
        // at (0, 3) this sum is 1 too small, so x has to go up to 1
        var program = IntegerProgram.Minimize(
            [4, 0], [AtLeast([191598899824, 612176639265], 1836529917796)], lower: [0, 0], upper: [3, 3]);

        Assert.Equal([1, 3], program.Position.AsSpan().ToArray());
        Assert.Equal(4, program.Value);
    }

    [Fact]
    public void Minimize_WhenTwoConstraintsOnFractionsAreNearlyTheSame_KeepsTheAnswer()
    {
        // the first minus the second is 1e-5 * (y - x) >= 5e-6, so y is at least x + 0.5. With 3x + 5y = 2.5 only x = 0
        // and y = 0.5 are left. Rounding is larger here, and must not make it look like no answer
        var program = IntegerProgram.Minimize(
            [-1, -1],
            [Exactly([3, 5], 2.5), AtMost([3.00001, 4.99999], 2.499995)],
            lower: [0, 0],
            upper: [4, 4],
            fractional: [0, 1]);

        Assert.Equal(-0.5, program.Value, 1e-9);
    }

    [Fact]
    public void Minimize_WhenAFractionHasASmallFactor_AllowsItsRounding()
    {
        // for x = 2, 0.001y = 4.0025 - 4.002 leaves y = 0.5, the most that it can be. But 4.0025 is rounded in its 16th
        // digit, and divided by 0.001 that moves y by 1e-12
        var program = IntegerProgram.Minimize(
            [1, 1],
            [Exactly([2.001, 0.001], 4.0025), AtMost([0, 1], 0.5)],
            lower: [0, 0],
            upper: [5, 5],
            fractional: [1]);

        Assert.Equal(2, program.Position[0]);
        Assert.Equal(0.5, program.Position[1], 1e-9);
    }

    [Theory]
    [InlineData(1, 0.3 / 0.1, 3)] // 2.9999999999999996
    [InlineData(1e14, 0.3 / 0.1 * 1e14, 3)]
    [InlineData(0.1, 99.9999999999986, 1000)] // 0.1 added up a thousand times
    [InlineData(1e-100, 3e-100, 3)]
    [InlineData(1e100, 3e100, 3)] // 3 * 1e100 is 4e84 more than 3e100
    [InlineData(1, 3 - 1e-9, 2)]
    [InlineData(1e6, 1e6 - 5e-7, 1)]
    [InlineData(1e6, 1e6 - 2e-6, 0)]
    [InlineData(1e8, 1e8 - 5e-7, 1)]
    [InlineData(1e8, 1e8 - 5e-6, 0)]
    [InlineData(1e14, 4e14 - 0.0625, 4)]
    [InlineData(1e15, 3e15 - 0.5, 2)]
    [InlineData(0.1, 0.3 - 1e-10, 2)]
    [InlineData(1e12, 3e12 - 0.5, 2)]
    [InlineData(1e12, 3e12 - 1, 2)]
    [InlineData(1e11, 3e11 - 0.05, 2)]
    [InlineData(1e12, 0.3 / 0.1 * 1e12, 3)]
    public void Maximize_WhenALimitIsNearlyReached_AllowsOnlyRounding(double factor, double limit, double expected)
    {
        var most = IntegerProgram.Maximize([1], [AtMost([factor], limit)], lower: [0], upper: [2000]);
        Assert.Equal(expected, most.Value);

        // the same below 0, with a lower limit
        var least = IntegerProgram.Minimize([1], [AtLeast([factor], -limit)], lower: [-2000], upper: [0]);
        Assert.Equal(-expected, least.Value);
    }

    [Theory]
    [InlineData(3, 0.9e-12, true)] // a share of the limit
    [InlineData(3, 1.1e-12, false)]
    [InlineData(1e7, 0.9e-13, true)] // 9e-7
    [InlineData(1e7, 1.1e-13, false)] // 1.1e-6
    public void Maximize_WhenAnInputIsNearlyWhole_AllowsATrillionthAndAtMostAMillionth(
        double whole, double share, bool isAllowed)
    {
        var upper = whole * (1 - share);

        Assert.Equal(isAllowed ? whole : whole - 1, IntegerProgram.Maximize([1], [], lower: [0], [upper]).Value);

        // with no other number to choose, there is no answer
        if (isAllowed) Assert.Equal(whole, IntegerProgram.Maximize([1], [], lower: [whole], [upper]).Value);
        else Assert.Throws<ArgumentException>("lower", () => IntegerProgram.Maximize([1], [], lower: [whole], [upper]));
    }

    [Theory]
    [InlineData(0.9e-12, 3)]
    [InlineData(1.1e-12, 2)]
    public void Maximize_WhenASumOfFractionsMissesItsLimit_AllowsATrillionthOfItsTerms(double share, double expected)
    {
        // 0.7 * 3 is 2.1
        var program = IntegerProgram.Maximize([1], [AtMost([0.7], 2.1 * (1 - share))], lower: [0]);

        Assert.Equal(expected, program.Value);
    }

    [Theory]
    [InlineData(-32, true)]
    [InlineData(-35, false)]
    public void Maximize_WhenTwoConstraintsAgreeToManyDigits_ThrowsWhereALinearProgramDoes(int power, bool isFound)
    {
        // the second less the first is d * x <= 2d, so x is at most 2
        var d = Math.Pow(2, power);
        IntegerProgram Solve() => IntegerProgram.Maximize(
            [1, 0], [AtLeast([1, 1], 3), AtMost([1 + d, 1], 3 + 2 * d)], lower: [0, 0]);

        if (isFound) Assert.Equal(2, Solve().Value);
        else AssertFails("rounding became too large", Solve);
    }

    [Theory]
    [InlineData(-0.05, 1)]
    [InlineData(-2.7e-17, 0)] // 0.3 - 0.1 - 0.2
    public void Maximize_WhenLargeTermsCancel_KeepsTheSmallLimit(double limit, double expected)
    {
        // 1e11 * (x - y) is a whole number of 1e11, whatever the size of its terms
        var program = IntegerProgram.Maximize([1, -1], [AtMost([1e11, -1e11], limit)], lower: [0, 0], upper: [3, 3]);
        Assert.Equal(-expected, program.Value);

        // 0.1 * 3 - 0.3 is 5.6e-17, and means 0
        Assert.Equal(3, IntegerProgram.Maximize([1, 0], [AtMost([0.1, -0.3], 0)], lower: [0, 0], upper: [3, 1]).Value);
    }

    [Fact]
    public void Maximize_WhenALimitIsSmallBesideItsFactors_KeepsIt()
    {
        // 1e11 * (x - y) is at most -0.5, so x - y is below 0, and -1 is the most for whole numbers
        var program = IntegerProgram.Maximize([1, -1], [AtMost([1e11, -1e11], -0.5)], lower: [0, 0], upper: [3, 3]);

        Assert.Equal(-1, program.Value);
    }

    [Fact]
    public void Maximize_WhenTheLimitsOfAnInputMeet_AllowsOnlyRounding()
    {
        // 0.3 / 0.1 is 2.9999999999999996, and 3 * 0.1 * 10 is 3.0000000000000004
        Assert.Equal(3, IntegerProgram.Maximize([1], [], lower: [3], upper: [0.3 / 0.1]).Value);
        Assert.Equal(3, IntegerProgram.Minimize([1], [], lower: [3 * 0.1 * 10], upper: [3]).Value);

        Assert.Throws<ArgumentException>("lower", () => IntegerProgram.Maximize([1], [], [3], [3 - 1e-9]));

        // a fraction has the limit as it is written
        Assert.Throws<ArgumentException>(
            "lower", () => IntegerProgram.Maximize([1], [], [3], [0.3 / 0.1], fractional: [0]));
    }

    [Fact]
    public void Minimize_WhenTheValueHasNoEnd_FirstLooksForAWholePosition()
    {
        // y can rise for ever, but no whole x has 2x = 1
        double[] half = [2, 0];
        AssertFails("has a fraction", () => IntegerProgram.Minimize([0, -1], [Exactly(half, 1)], [0, 0]));
        AssertFails("has a fraction", () => IntegerProgram.Maximize([0, 1], [Exactly(half, 1)], [0, 0]));

        AssertFails("fall without end, as nothing stops input 1",
            () => IntegerProgram.Minimize([0, -1], [Exactly(half, 2)], [0, 0]));
        AssertFails("rise without end, as nothing stops input 1",
            () => IntegerProgram.Maximize([0, 1], [Exactly(half, 1)], [0, 0], fractional: [0]));

        // 2x - 2y is even, but x and y can go on for ever
        AssertFails("in 100 branches, and there may be none",
            () => IntegerProgram.Maximize([1, 1], [Exactly([2, -2], 1)], [0, 0], maxBranches: 100));

        // 0.6 keeps these limits, so they are not in conflict
        AssertFails("has a fraction", () => IntegerProgram.Minimize([1], [AtMost([1], 0.7)], [0.5], [1.5]));
    }

    [Fact]
    public void Minimize_WhenABranchIsImpossible_LooksInTheOthers()
    {
        // 4x + 4y + 2z <= 36 leaves a few hundred positions, and trying them all gives 29 at (5, 4, 0)
        // a slope of 0 came out as 1e-17 beside a limit that is missing, which hid that one branch is impossible
        LinearConstraint[] constraints =
        [
            AtLeast([4, -1, 1], 14),
            AtMost([-3, 0, -2], -14),
            AtMost([4, 4, 2], 36),
            AtLeast([0, 3, 1], 11),
            AtMost([3, -1, 3], 11)
        ];

        var program = IntegerProgram.Minimize([5, 1, 3], constraints, lower: [0, 0, 0]);

        Assert.Equal([5, 4, 0], program.Position.AsSpan().ToArray());
        Assert.Equal(29, program.Value);
    }

    [Fact]
    public void Minimize_WhenASmallSlopeHasALargeLimit_CountsIt()
    {
        // a slope below 1e-10 proves that a branch is impossible, because its limit is 1e8. The value is that of HiGHS
        var program = IntegerProgram.Minimize(
            [0, 0, 0, 0, 4, 0, 0],
            [
                AtLeast([-1000, -3, -1, 0, 5000, 0, -2000], 150020014),
                AtMost([111, -9, -6000, 0, 111, 0, -4], 121069981),
                Between([8, -3000, -296, 0, 259, 0, 2], 0, 13543978),
                Exactly([-9000, 0, 4, -37, -6000, -1, -4], -119873),
                AtMost([1, 0, 0, 0, 0, 0, 5000], 51631799)
            ],
            lower: [-20003, -Infinity, -20004, -6, 0, -4, 9997],
            upper: [0, 4, -20000, 0, 30000, 0, 10003]);

        Assert.Equal(120000, program.Value);
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyParallel_FindsTheAnswer()
    {
        // 2721 * 1963 - 3549 * 1505 is only 78, and at (30, 23) the sums are 3 and -1
        var two = IntegerProgram.Minimize(
            [1, 0], [AtMost([2721, -3549], 3), Exactly([-1505, 1963], -1)], lower: [0, 0]);
        Assert.Equal([30, 23], two.Position.AsSpan().ToArray());

        // trying all 512 positions gives (1, 7, 1), which is worth -41. The third and fourth are -2 and 2 times the
        // second, and the last three nearly follow from it
        var three = IntegerProgram.Minimize(
            [9, -7, -1],
            [
                AtMost([-161705, 24672, -10999], 100000),
                AtMost([26222, -16630, 90188], 0),
                AtMost([-52444, 33260, -180376], 0),
                AtMost([52444, -33260, 180376], 1),
                AtLeast([26221, -16631, 90187], -10),
                AtLeast([78665, -49891, 270565], -100007),
                AtMost([-26221, 16630, -90189], 0)
            ],
            lower: [0, 0, 0],
            upper: [7, 7, 7]);
        Assert.Equal([1, 7, 1], three.Position.AsSpan().ToArray());
        Assert.Equal(-41, three.Value);
    }

    private static void AssertFails(string reason, Func<IntegerProgram> solve) =>
        Assert.Contains(reason, Assert.Throws<CalculationException>(solve).Message);

    private static double Draw(Random random, double largest) => largest * (2 * random.NextDouble() - 1);

    /// <summary>The sum of the factors times x. A factor beyond the end of x is left out.</summary>
    private static double Sum(ReadOnlySpan<double> factors, double[] x)
    {
        var sum = 0.0;
        for (var j = 0; j < x.Length; j++) sum += factors[j] * x[j];

        return sum;
    }

    private static bool Keeps(LinearConstraint[] constraints, double[] x) =>
        constraints.All(limit => Sum(limit.Factors, x) >= limit.Lower && Sum(limit.Factors, x) <= limit.Upper);

    /// <summary>Every position with whole inputs from 0 to 3.</summary>
    private static IEnumerable<double[]> Positions(int inputs) =>
        Enumerable.Range(0, 1 << 2 * inputs).Select(k =>
            Enumerable.Range(0, inputs).Select(j => (double)(k >> 2 * j & 3)).ToArray());
}
