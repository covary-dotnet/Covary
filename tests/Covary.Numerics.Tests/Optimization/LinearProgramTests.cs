using Covary.Numerics.Arithmetic;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

public class LinearProgramTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Maximize_WhenTwoProductsShareThreeMachines_FindsTheBestPlan()
    {
        // the example of Hillier and Lieberman. Corners of the region: (0, 0), (4, 0), (4, 3), (2, 6) and (0, 6),
        // where 3x + 5y is 0, 12, 27, 36 and 30
        var factory = LinearProgram.Maximize(
            [3, 5],
            [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18)],
            lower: [0, 0]);

        AssertClose([2, 6], factory.Position.AsSpan());
        Assert.Equal(36, factory.Value, 1e-13);

        // 3x + 5y = 1.5 * (2y) + 1 * (3x + 2y), and x at most 4 does not hold the answer back
        AssertClose([0, 1.5, 1], factory.ShadowPrices.AsSpan());
        Assert.False(double.IsNegative(factory.ShadowPrices[0])); // it would print as -0
    }

    [Fact]
    public void Minimize_WhenTheValueIsTheNegative_FindsTheSamePlanWithNegativePrices()
    {
        var factory = LinearProgram.Minimize(
            [-3, -5],
            [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18)],
            lower: [0, 0]);

        AssertClose([2, 6], factory.Position.AsSpan());
        Assert.Equal(-36, factory.Value, 1e-13);
        AssertClose([0, -1.5, -1], factory.ShadowPrices.AsSpan());
    }

    [Fact]
    public void Minimize_WhenFoodsMustHaveEnoughEnergy_FindsTheCheapestDiet()
    {
        // for 100 g:       bread  milk  potatoes  cheese
        double[] price = [0.60, 1.10, 0.35, 2.40];
        double[] energy = [240, 60, 77, 400];
        double[] protein = [8, 3.4, 2, 25];
        double[] calcium = [100, 120, 10, 720];

        var diet = LinearProgram.Minimize(
            price,
            [Between(energy, 2000, 2500), AtLeast(protein, 55), AtLeast(calcium, 800)],
            lower: [0, 0, 0, 0],
            upper: [5, 10, 8, 10]);

        // bread and potatoes give the cheapest energy: 5 * 240 + 8 * 77 = 1816. Cheese gives the other 184 kcal
        AssertClose([5, 0, 8, 0.46], diet.Position.AsSpan());
        Assert.Equal(5 * 0.60 + 8 * 0.35 + 0.46 * 2.40, diet.Value, 1e-13);

        // 1 more kcal is 1/400 of 100 g of cheese
        AssertClose([2.40 / 400, 0, 0], diet.ShadowPrices.AsSpan());
    }

    [Fact]
    public void Minimize_WhenTwoFactoriesSupplyThreeShops_FindsTheCheapestRoutes()
    {
        // x[3 * factory + shop]. HiGHS gives the same 775
        double[] cost = [8, 6, 10, 9, 12, 13];
        double[] From(int factory) => [.. Enumerable.Range(0, 6).Select(x => x / 3 == factory ? 1.0 : 0)];
        double[] To(int shop) => [.. Enumerable.Range(0, 6).Select(x => x % 3 == shop ? 1.0 : 0)];

        var lorries = LinearProgram.Minimize(
            cost,
            [AtMost(From(0), 60), AtMost(From(1), 50), AtLeast(To(0), 30), AtLeast(To(1), 40), AtLeast(To(2), 25)],
            lower: new double[6]);

        AssertClose([0, 40, 20, 30, 0, 5], lorries.Position.AsSpan());
        Assert.Equal(6 * 40 + 10 * 20 + 9 * 30 + 13 * 5, lorries.Value, 1e-12);

        // room for 1 more at the first factory sends 1 to the third shop for 10 in place of 13
        AssertClose([-3, 0, 9, 9, 13], lorries.ShadowPrices.AsSpan());
    }

    [Fact]
    public void Minimize_WhenSalesPeakInSummer_MakesAndStoresInTime()
    {
        double[] sales = [30, 20, 25, 40, 60, 90, 110, 100, 70, 50, 40, 80];
        var costs = new double[24];
        var balance = new LinearConstraint[12];
        for (var t = 0; t < 12; t++)
        {
            // the first 12 inputs are made, for 5 each, and the next 12 stay in store, for 0.4 a month
            (costs[t], costs[12 + t]) = (5, 0.4);

            // made, plus in store before, minus in store after, is sold
            var row = new double[24];
            (row[t], row[12 + t]) = (1, -1);
            if (t > 0) row[12 + t - 1] = 1;
            balance[t] = Exactly(row, sales[t]);
        }

        var plan = LinearProgram.Minimize(
            costs,
            balance,
            lower: new double[24],
            upper: [.. Enumerable.Repeat(75.0, 12), .. Enumerable.Repeat(100.0, 12)]);

        // work back from the peak: 35 too few in July, 25 in August and 15 in June are made from May back to March
        AssertClose([30, 20, 50, 75, 75, 75, 75, 75, 70, 50, 45, 75], plan.Position[..12].AsSpan());
        AssertClose([0, 0, 25, 60, 75, 60, 25, 0, 0, 0, 5, 0], plan.Position[12..].AsSpan());
        Assert.Equal(5 * 715 + 0.4 * 250, plan.Value, 1e-11);

        // one more to sell in August is made in March, and is in store for 5 months
        Assert.Equal(5 + 5 * 0.4, plan.ShadowPrices[7], 1e-13);
    }

    [Fact]
    public void Minimize_WhenLowerIsEmpty_LetsAnInputBeNegative()
    {
        // x + 3y = 3 and 3x + y = -3 meet at (-1.5, 1.5), and x + y = ((x + 3y) + (3x + y)) / 4
        var result = LinearProgram.Minimize([1, 1], [AtLeast([1, 3], 3), AtLeast([3, 1], -3)], lower: []);

        AssertClose([-1.5, 1.5], result.Position.AsSpan());
        Assert.Equal(0, result.Value, 1e-14);
        AssertClose([0.25, 0.25], result.ShadowPrices.AsSpan());
    }

    [Fact]
    public void Minimize_WhenOnePointIsAMistake_FindsTheLineOfLeastAbsoluteErrors()
    {
        // y = 10 - 2x, except for the last point. The inputs are a, b and the size of each error
        // error is at least y - (a + b * x) and at least (a + b * x) - y
        double[] y = [10, 8, 6, 4, 2, -20];
        var constraints = new List<LinearConstraint>();
        for (var i = 0; i < 6; i++)
        {
            var row = new double[8];
            (row[0], row[1], row[2 + i]) = (1, i, 1);
            constraints.Add(AtLeast(row, y[i]));
            row[2 + i] = -1;
            constraints.Add(AtMost(row, y[i]));
        }

        var line = LinearProgram.Minimize(
            [0, 0, 1, 1, 1, 1, 1, 1], constraints.ToArray(), lower: [-Infinity, -Infinity, 0, 0, 0, 0, 0, 0]);

        AssertClose([10, -2, 0, 0, 0, 0, 0, 20], line.Position.AsSpan());
    }

    [Fact]
    public void Minimize_WhenThereAreNoConstraints_PutsEachInputOnItsCheaperLimit()
    {
        var result = LinearProgram.Minimize([2, -3, 1], [], lower: [1, 0, 7], upper: [5, 4, 7]);

        Assert.Equal([1, 4, 7], result.Position.AsSpan().ToArray());
        Assert.Equal(-3, result.Value);
        Assert.Equal(0, result.ShadowPrices.Length);
    }

    [Fact]
    public void ShadowPrices_WhenThreeLimitsMeet_GiveOneOfTheTwoPrices()
    {
        // with x at most 2, all three limits meet at (2, 6). One hour more on the second machine is then worth 1.5
        // and one hour less costs 2.5, because x cannot go up to make good for y
        var factory = LinearProgram.Maximize(
            [3, 5],
            [AtMost([1, 0], 2), AtMost([0, 2], 12), AtMost([3, 2], 18)],
            lower: [0, 0]);

        AssertClose([2, 6], factory.Position.AsSpan());
        Assert.InRange(factory.ShadowPrices[1], 1.5 - 1e-13, 2.5 + 1e-13);
    }

    [Fact]
    public void Minimize_WhenLimitsAreInConflict_NamesThem()
    {
        // x + y at least 10 cannot be, with x at most 4 and y at most 5. The other two do not matter
        var error = Assert.Throws<CalculationException>(() => LinearProgram.Minimize(
            [1, 1, 1],
            [AtMost([0, 0, 1], 8), AtLeast([1, 1, 0], 10), AtMost([1, 0, 0], 4)],
            lower: [0, 0, 0],
            upper: [Infinity, 5, 9]));

        Assert.Equal(
            "These cannot all be true at once: constraints[1], [2], and the limits of input 1", error.Message);
    }

    [Fact]
    public void Minimize_WhenTheValueHasNoEnd_NamesTheInputs()
    {
        var falling = Assert.Throws<CalculationException>(
            () => LinearProgram.Minimize([1, 1], [AtMost([1, 1], 10)], lower: [0, -Infinity]));
        Assert.Equal("The value can fall without end, as nothing stops input 1", falling.Message);

        var rising = Assert.Throws<CalculationException>(
            () => LinearProgram.Maximize([1, 1], [Exactly([1, -1], 0)], lower: [0, 0]));
        Assert.Equal("The value can rise without end, as nothing stops inputs 0, 1", rising.Message);

        // here the last step lets go of the constraint, which is not an input
        var constraint = Assert.Throws<CalculationException>(
            () => LinearProgram.Minimize([-1, 1, 2], [AtMost([-1, 2, -1], -1)], lower: [0, 0, 0]));
        Assert.Equal("The value can fall without end, as nothing stops input 0", constraint.Message);

        // without lower, that is the first place to look
        var noLower = Assert.Throws<CalculationException>(
            () => LinearProgram.Minimize([1], [AtMost([1], 10)], lower: []));
        Assert.EndsWith("input 0. A limit may be missing, such as 0 in lower", noLower.Message);
    }

    [Fact]
    public void Minimize_WhenAnArgumentIsNotValid_SaysWhichOne()
    {
        var constraint = AtMost([1, 1], 4);

        AssertThrows("costs[1] is NaN", () => LinearProgram.Minimize([1, double.NaN], [constraint], lower: []));
        AssertThrows("At least one value", () => LinearProgram.Minimize([], [], lower: []));
        AssertThrows("gains[0] is", () => LinearProgram.Maximize([Infinity, 1], [constraint], lower: []));
        AssertThrows(
            "constraints[1] has 1 factors, but there are 2 inputs",
            () => LinearProgram.Minimize([1, 1], [constraint, AtMost([1], 4)], lower: []));
        AssertThrows("constraints[1] is null", () => LinearProgram.Minimize([1, 1], [constraint, null!], lower: []));
        AssertThrows("Expected 2 limits, but got 1", () => LinearProgram.Minimize([1, 1], [constraint], lower: [0]));
        AssertThrows(
            "lower[1] is 3, but upper[1] is 2",
            () => LinearProgram.Minimize([1, 1], [constraint], lower: [0, 3], upper: [1, 2]));
        AssertThrows(
            "lower[0] is NaN", () => LinearProgram.Minimize([1, 1], [constraint], lower: [double.NaN, 0]));
        AssertThrows(
            $"lower[0] is {Infinity}", () => LinearProgram.Minimize([1, 1], [constraint], lower: [Infinity, 0]));

        static void AssertThrows(string message, Func<LinearProgram> solve) =>
            Assert.StartsWith(message, Assert.ThrowsAny<ArgumentException>(solve).Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e4)]
    [InlineData(1e8)]
    public void Minimize_WhenProgramsAreRandom_AgreesWithTryingEveryCornerInFractions(double large)
    {
        var random = new Random(1);
        for (var trial = 0; trial < 400; trial++)
        {
            // small whole numbers, so that many limits meet in one corner and many programs have no answer
            var costs = Row();
            var constraints = Enumerable.Range(0, random.Next(1, 7))
                .Select(_ => (Kind: random.Next(3), Factors: Row(), Limit: random.Next(-6, 13)))
                .Select(c => c.Kind switch
                {
                    0 => AtMost(c.Factors, c.Limit),
                    1 => AtLeast(c.Factors, c.Limit),
                    _ => Exactly(c.Factors, c.Limit)
                })
                .ToArray();

            var expected = LowestAtACorner(costs, constraints, upper: 5);
            AssertSolves(expected, costs, constraints, upper: 5);

            // without upper limits, the value has no end if it is lower with more room. No corner is as far as 1e14
            expected = LowestAtACorner(costs, constraints, upper: 100_000_000_000_000);
            var isEndless = expected != LowestAtACorner(costs, constraints, upper: 200_000_000_000_000);
            if (isEndless) AssertFails("The value can fall without end", costs, constraints, upper: Infinity);
            else AssertSolves(expected, costs, constraints, upper: Infinity);
        }

        double[] Row() => [Factor(), Factor()];
        double Factor() => random.Next(-3, 4) * (large > 1 && random.Next(2) == 0 ? large : 1);
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyParallel_AgreesWithTryingEveryCornerInFractions()
    {
        // each row is a few times the first, and then up to 1 beside it. Every limit is met at x, or missed by 1
        var random = new Random(1);
        for (var trial = 0; trial < 400; trial++)
        {
            double[] first = [random.Next(-999, 1000), random.Next(-999, 1000)];
            double[] x = [random.Next(0, 6), random.Next(0, 6)];
            var constraints = Enumerable.Range(0, random.Next(2, 6))
                .Select(_ => random.Next(-3, 4))
                .Select(times => (double[])[.. first.Select(factor => times * factor + random.Next(-1, 2))])
                .Select(row => (Row: row, Limit: row[0] * x[0] + row[1] * x[1] + random.Next(-1, 2)))
                .Select(c => random.Next(3) switch
                {
                    0 => AtMost(c.Row, c.Limit),
                    1 => AtLeast(c.Row, c.Limit),
                    _ => Exactly(c.Row, c.Limit)
                })
                .ToArray();
            double[] costs = [random.Next(-3, 4), random.Next(-3, 4)];

            AssertSolves(LowestAtACorner(costs, constraints, upper: 5), costs, constraints, upper: 5);
        }
    }

    private static void AssertSolves(
        Fraction? expected, double[] costs, LinearConstraint[] constraints, double upper)
    {
        if (expected is null)
        {
            AssertFails("These cannot all be true", costs, constraints, upper);
            return;
        }

        var result = LinearProgram.Minimize(costs, constraints, lower: [0, 0], [upper, upper]);
        var value = expected.Value.ToDouble();
        Assert.Equal(value, result.Value, 1e-12 * (1 + Math.Abs(value)));
        Assert.All(result.Position.AsSpan().ToArray(), x => Assert.InRange(x, 0, upper));
    }

    private static void AssertFails(string reason, double[] costs, LinearConstraint[] constraints, double upper)
    {
        var error = Assert.Throws<CalculationException>(
            () => LinearProgram.Minimize(costs, constraints, lower: [0, 0], [upper, upper]));
        Assert.StartsWith(reason, error.Message);
    }

    /// <summary>
    /// The lowest value of two inputs from 0 to upper, or null if no point keeps every limit. The lowest value is
    /// always at a corner, where two limits meet.
    /// </summary>
    private static Fraction? LowestAtACorner(double[] costs, LinearConstraint[] constraints, long upper)
    {
        // each limit is a * x + b * y <= c
        List<(long A, long B, long C)> limits = [(-1, 0, 0), (0, -1, 0), (1, 0, upper), (0, 1, upper)];
        foreach (var constraint in constraints)
        {
            var (a, b) = ((long)constraint.Factors[0], (long)constraint.Factors[1]);
            if (double.IsFinite(constraint.Upper)) limits.Add((a, b, (long)constraint.Upper));
            if (double.IsFinite(constraint.Lower)) limits.Add((-a, -b, -(long)constraint.Lower));
        }

        Fraction? lowest = null;
        foreach (var p in limits)
        {
            foreach (var q in limits)
            {
                var determinant = (Fraction)p.A * q.B - (Fraction)p.B * q.A;
                if (determinant == 0) continue;

                var x = ((Fraction)p.C * q.B - (Fraction)p.B * q.C) / determinant;
                var y = ((Fraction)p.A * q.C - (Fraction)p.C * q.A) / determinant;
                if (limits.Any(limit => (Fraction)limit.A * x + (Fraction)limit.B * y > limit.C)) continue;

                var value = (Fraction)(long)costs[0] * x + (Fraction)(long)costs[1] * y;
                if (lowest is null || value < lowest) lowest = value;
            }
        }

        return lowest;
    }

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 1e-12);
        }
    }
}
