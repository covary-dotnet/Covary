using System.Globalization;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

public class IntegerProgramTests
{
    [Fact]
    public void Maximize_WhenThingsGoInABag_FindsTheBestChoice()
    {
        // 4, 3 and 3 kg, worth 9, 6 and 6, in a bag for 6 kg. The first is worth the most for each kg, but leaves 2 kg
        // empty. The other two fill the bag
        var bag = IntegerProgram.Maximize([9, 6, 6], [AtMost([4, 3, 3], 6)], lower: [0, 0, 0], upper: [1, 1, 1]);

        AssertIs([0, 1, 1], bag);
        Assert.Equal(12, bag.Value);
    }

    [Fact]
    public void Minimize_WhenVansCarryParcels_IsNotTheRoundedAnswer()
    {
        // a large van takes 9 parcels for 100, and a small one takes 4 for 50. There are 22 parcels
        // with fractions, 22 / 9 = 2.44 large ones are cheapest. That rounds to 2, too few, or 3, for 300
        var vans = IntegerProgram.Minimize([100, 50], [AtLeast([9, 4], 22)], lower: [0, 0]);

        AssertIs([2, 1], vans); // 18 + 4 parcels
        Assert.Equal(250, vans.Value);
    }

    [Fact]
    public void Maximize_WhenAnInputNeedNotBeWhole_KeepsItsFraction()
    {
        // tables take 3 hours and bring in 5, and paint brings in 1 for each litre and takes half an hour
        // with 10 hours, 3 tables leave 1 hour for 2 litres, but there are only 1.5
        var workshop = IntegerProgram.Maximize(
            [5, 1], [AtMost([3, 0.5], 10)], lower: [0, 0], upper: [10, 1.5], fractional: [1]);

        AssertIs([3, 1.5], workshop);
        Assert.Equal(16.5, workshop.Value);
    }

    [Fact]
    public void Minimize_WhenHalfOfAFreeInputWouldDo_StillTakesAWholeOne()
    {
        // x + 2y is at least 1, x costs 1 and may be a fraction, and y is free. Half a y would do, and rounds to 0,
        // which leaves x = 1. But a whole y costs nothing either
        var program = IntegerProgram.Minimize([1, 0], [AtLeast([1, 2], 1)], [0, 0], [3, 3], fractional: [0]);

        AssertIs([0, 1], program);
        Assert.Equal(0, program.Value);
    }

    [Fact]
    public void Maximize_WhenPiecesFillABarExactly_WastesNothing()
    {
        // pieces of 83 and 10 mm from a bar of 6802 mm, at most 100 of each. The last digit of 83x has to be 2, so x is
        // 4, 14, ..., 74, and only 83 * 74 + 10 * 66 = 6142 + 660 fits. With 77 and 41, 1 mm is left
        var bar = IntegerProgram.Maximize([83, 10], [AtMost([83, 10], 6802)], lower: [0, 0], upper: [100, 100]);

        AssertIs([74, 66], bar);
        Assert.Equal(6802, bar.Value);
    }

    [Fact]
    public void Minimize_WhenEveryPositionCanBeTried_FindsTheSameValue()
    {
        // 500 programs with up to 4 inputs, of whole numbers from -9 to 9. Every fifth has an equality, a factor of
        // 1e6 in each constraint, or costs of 1e6. Whether there is an answer has to agree too
        var random = new Random(1);
        var answers = 0;
        for (var trial = 0; trial < 500; trial++)
        {
            var inputs = random.Next(1, 5);
            double[] Row(bool hasLarge) =>
                [.. Enumerable.Range(0, inputs).Select(j => random.Next(-9, 10) * (hasLarge && j == 0 ? 1e6 : 1))];
            var costs = Row(hasLarge: trial % 5 == 3);
            double[] lower = [.. Enumerable.Range(0, inputs).Select(_ => (double)random.Next(-2, 1))];
            double[] upper = [.. lower.Select(least => least + random.Next(0, 5))];
            LinearConstraint[] constraints =
            [
                .. Enumerable.Range(0, random.Next(1, 4)).Select(i =>
                {
                    var row = Row(hasLarge: trial % 5 == 2);
                    var limit = Sum(row, [.. lower.Zip(upper, (l, u) => (double)random.Next((int)l, (int)u + 1))]);
                    return trial % 5 == 1 && i == 0 ? Exactly(row, limit)
                        : random.Next(3) == 0 ? AtLeast(row, limit + random.Next(-2, 3))
                        : AtMost(row, limit + random.Next(-2, 3));
                })
            ];

            var allowed = Positions(lower, upper).Where(x => constraints.All(constraint => Keeps(constraint, x)));
            var values = allowed.Select(x => Sum(costs, x)).ToArray();
            if (values.Length == 0)
            {
                Assert.Throws<CalculationException>(
                    () => IntegerProgram.Minimize(costs, constraints, lower, upper));
                continue;
            }

            var program = IntegerProgram.Minimize(costs, constraints, lower, upper);
            var position = program.Position.AsSpan().ToArray();
            Assert.Equal(values.Min(), program.Value);
            Assert.All(position, x => Assert.Equal(Math.Round(x), x));
            Assert.All(constraints, constraint => Assert.True(Keeps(constraint, position)));
            answers++;
        }

        Assert.InRange(answers, 200, 400);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(20)]
    public void Maximize_WhenThereIsATolerance_IsAtMostThatFarFromTheBest(double tolerance)
    {
        // each thing is worth its weight and 10 more, which makes it hard to rule choices out
        var random = new Random(1);
        int[] weights = [.. Enumerable.Range(0, 15).Select(_ => random.Next(10, 100))];

        // best[kg] is the most that fits into so many kg, with the things so far: a new one stays out, or goes in
        var best = new int[401];
        foreach (var weight in weights)
        {
            for (var kg = 400; kg >= weight; kg--) best[kg] = Math.Max(best[kg], best[kg - weight] + weight + 10);
        }

        var bag = IntegerProgram.Maximize(
            [.. weights.Select(weight => weight + 10.0)],
            [AtMost([.. weights.Select(weight => (double)weight)], 400)],
            lower: new double[15],
            upper: [.. weights.Select(_ => 1.0)],
            tolerance: tolerance);

        Assert.InRange(bag.Value, best[400] - tolerance, best[400]);
    }

    [Fact]
    public void Maximize_WhenRoundingLeavesAlmostAWholeNumber_TakesTheWholeOne()
    {
        // 0.1 * 3 is 0.30000000000000004, so x = 3 only fits if rounding is allowed for
        var program = IntegerProgram.Maximize([1], [AtMost([0.1], 0.3)], lower: [0]);

        AssertIs([3], program);
    }

    [Fact]
    public void Maximize_WhenLimitsAreNotWhole_StaysInside()
    {
        var program = IntegerProgram.Maximize([1, -1], [], lower: [0.5, 0.5], upper: [3.9, 3.9]);

        AssertIs([3, 1], program);
    }

    [Fact]
    public void Maximize_WhenALimitIsWholeApartFromRounding_TakesTheWholeNumber()
    {
        // 0.3 / 0.1 is 2.9999999999999996, and 3 * 0.1 * 10 is 3.0000000000000004
        AssertIs([3], IntegerProgram.Maximize([1], [], lower: [0], upper: [0.3 / 0.1]));
        AssertIs([3], IntegerProgram.Minimize([1], [], lower: [3 * 0.1 * 10]));

        // 0.1 added up a thousand times is 99.9999999999986
        var sum = Enumerable.Repeat(0.1, 1000).Aggregate((total, value) => total + value);
        AssertIs([100], IntegerProgram.Maximize([1], [], lower: [0], upper: [sum]));

        // a large limit is not passed
        AssertIs([1e15], IntegerProgram.Maximize([1], [], lower: [0], upper: [1e15]));
        AssertIs([1e12], IntegerProgram.Maximize([1], [], lower: [0], upper: [1e12 + 0.5]));
        AssertIs([1e14 + 1], IntegerProgram.Maximize([1], [], lower: [0], upper: [1e14 + 1.5]));
    }

    [Fact]
    public void Maximize_WhenAnAmountIsHuge_StillFindsTheBestOfTheRest()
    {
        // 1e12 that is there in any case, and a bag with things worth a few tenths each
        var random = new Random(1);
        for (var trial = 0; trial < 15; trial++)
        {
            double[] weights = [0, .. Enumerable.Range(0, 7).Select(_ => (double)random.Next(10, 100))];
            double[] worth = [1e12, .. weights[1..].Select(weight => (weight + 10) / 10)];
            double[] lower = [1, 0, 0, 0, 0, 0, 0, 0];
            double[] upper = [1, 1, 1, 1, 1, 1, 1, 1];

            var bag = IntegerProgram.Maximize(worth, [AtMost(weights, 200)], lower, upper);

            var best = Positions(lower, upper).Where(x => Sum(weights, x) <= 200).Max(x => Sum(worth, x));
            Assert.Equal(best, bag.Value, 0.01);
        }
    }

    [Fact]
    public void Minimize_WhenThereIsNoWholePosition_SaysSo()
    {
        // 2x + 2y is even, so it is never 3
        var error = Assert.Throws<CalculationException>(
            () => IntegerProgram.Minimize([1, 1], [Exactly([2, 2], 3)], lower: [0, 0], upper: [5, 5]));
        Assert.Contains("has a fraction", error.Message);

        // without limits it can go on looking for ever
        var endless = Assert.Throws<CalculationException>(
            () => IntegerProgram.Minimize([0, 0], [Exactly([2, -2], 1)], lower: [], maxBranches: 100));
        Assert.Contains("in 100 branches, and there may be none", endless.Message);
    }

    [Fact]
    public void Maximize_WhenItGivesUp_SaysHowGoodTheBestSoFarIs()
    {
        var error = Assert.Throws<CalculationException>(() => Bag(tolerance: 0));
        Assert.Contains("After 5 branches the best value is 9, but 12 may be possible", error.Message);
        Assert.Contains("a tolerance of 3", error.Message);

        // with that tolerance, the same search is good enough
        Assert.InRange(Bag(tolerance: 3).Value, 9, 12);

        static IntegerProgram Bag(double tolerance) => IntegerProgram.Maximize(
            [9, 6, 6],
            [AtMost([4, 3, 3], 6)],
            lower: [0, 0, 0],
            upper: [1, 1, 1],
            tolerance: tolerance,
            maxBranches: 5);
    }

    [Fact]
    public void Maximize_WhenGivenTheToleranceOfTheError_DoesNotGiveUpAgain()
    {
        var random = new Random(1);
        var stopped = 0;
        for (var trial = 0; trial < 200; trial++)
        {
            double[] weights = [.. Enumerable.Range(0, 8).Select(_ => (double)random.Next(10, 100))];
            double[] worth = [.. weights.Select(weight => weight + random.Next(0, 30))];
            IntegerProgram Bag(double tolerance) => IntegerProgram.Maximize(
                worth,
                [AtMost(weights, Math.Floor(weights.Sum() / 2))],
                lower: new double[8],
                upper: [.. worth.Select(_ => 1.0)],
                tolerance: tolerance,
                maxBranches: 7);

            try
            {
                Bag(tolerance: 0);
            }
            catch (CalculationException error)
            {
                // it names no tolerance if there is no answer yet
                if (error.Message.Split("tolerance of ") is not [_, var tolerance]) continue;

                stopped++;
                Bag(double.Parse(tolerance, CultureInfo.CurrentCulture)); // no error
            }
        }

        Assert.True(stopped > 50);
    }

    [Fact]
    public void Minimize_WhenManyLimitsMeet_DoesNotLoseItsWay()
    {
        // choose the fewest of 80 places, so that each is near one of them. HiGHS finds 6 too
        // one of the branches went round in a circle, because a value was 1e-17 beside its limit
        var random = new Random(224);
        LinearConstraint[] isNear =
        [
            .. Enumerable.Range(0, 80).Select(i => AtLeast(
                [.. Enumerable.Range(0, 80).Select(j => i == j || random.Next(5) == 0 ? 1.0 : 0)], 1))
        ];
        double[] ones = [.. isNear.Select(_ => 1.0)];

        Assert.Equal(6, IntegerProgram.Minimize(ones, isNear, lower: new double[80], upper: ones).Value);
    }

    [Fact]
    public void Maximize_WhenALinearProgramHasNoAnswer_GivesItsError()
    {
        var endless = Assert.Throws<CalculationException>(() => IntegerProgram.Maximize([1], [], lower: [0]));
        Assert.Contains("rise without end", endless.Message);

        var conflict = Assert.Throws<CalculationException>(
            () => IntegerProgram.Minimize([1], [AtMost([1], 1), AtLeast([1], 2)], lower: [0]));
        Assert.Contains("constraints[0], [1]", conflict.Message);
    }

    [Fact]
    public void Minimize_WhenAnArgumentIsWrong_NamesIt()
    {
        Assert.Throws<ArgumentException>("fractional", () => IntegerProgram.Minimize([1], [], [0], fractional: [1]));
        Assert.Throws<ArgumentOutOfRangeException>(
            "tolerance", () => IntegerProgram.Minimize([1], [], [0], tolerance: -1));
        Assert.Throws<ArgumentOutOfRangeException>(
            "maxBranches", () => IntegerProgram.Minimize([1], [], [0], maxBranches: 0));

        var error = Assert.Throws<ArgumentException>("lower", () => IntegerProgram.Minimize([1], [], [0.2], [0.8]));
        Assert.Contains("No whole number is from lower[0], 0.2, to upper[0], 0.8", error.Message);
    }

    [Fact]
    public void MinimizeAndMaximize_WhenTheCostsOrGainsAreWrong_SayWhich()
    {
        AssertThrows("At least one value", "costs", () => IntegerProgram.Minimize([], [], []));
        AssertThrows("costs[1] is NaN", "costs", () => IntegerProgram.Minimize([1, double.NaN], [], [0, 0], [1, 1]));
        AssertThrows(
            "costs[0] is ", "costs", () => IntegerProgram.Minimize([double.PositiveInfinity], [], [0], [1]));

        AssertThrows("At least one value", "gains", () => IntegerProgram.Maximize([], [], []));
        AssertThrows("gains[1] is NaN", "gains", () => IntegerProgram.Maximize([1, double.NaN], [], [0, 0], [1, 1]));
        AssertThrows(
            "gains[0] is ", "gains", () => IntegerProgram.Maximize([double.PositiveInfinity], [], [0], [1]));

        static void AssertThrows(string message, string name, Func<IntegerProgram> solve) =>
            Assert.StartsWith(message, Assert.Throws<ArgumentException>(name, solve).Message);
    }

    private static void AssertIs(double[] expected, IntegerProgram program) =>
        Assert.Equal(expected, program.Position.AsSpan().ToArray());

    private static double Sum(ReadOnlySpan<double> factors, double[] x)
    {
        var sum = 0.0;
        for (var j = 0; j < x.Length; j++) sum += factors[j] * x[j];

        return sum;
    }

    private static bool Keeps(LinearConstraint constraint, double[] x) =>
        Sum(constraint.Factors, x) >= constraint.Lower && Sum(constraint.Factors, x) <= constraint.Upper;

    /// <summary>Every position with whole inputs from lower to upper.</summary>
    private static IEnumerable<double[]> Positions(double[] lower, double[] upper) =>
        lower.Zip(upper).Aggregate(
            (IEnumerable<double[]>)[[]],
            (positions, limits) => positions.SelectMany(x =>
                Enumerable.Range(0, (int)(limits.Second - limits.First) + 1)
                    .Select(k => (double[])[.. x, limits.First + k])));
}
