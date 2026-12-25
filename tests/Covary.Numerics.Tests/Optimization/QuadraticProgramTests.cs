using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Tests.Optimization.Quadratic;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

public class QuadraticProgramTests
{
    private const double Infinity = double.PositiveInfinity;

    // the covariance of four shares over a year, and their returns
    private static readonly Matrix<double> Covariance = 0.0001 * Matrix<double>.From([
        [400, 60, 20, 0], [60, 225, 40, 10], [20, 40, 100, 5], [0, 10, 5, 25]]);
    private static readonly double[] Returns = [0.12, 0.08, 0.06, 0.03];

    [Fact]
    public void Minimize_WhenASumStopsTheFall_FindsTheLowestPointOnItsLimit()
    {
        // x^2 + y^2 - 2x - 5y is lowest at (1, 2.5), but x + y may only be 2
        // on that line y = 2 - x, so the value is 2x^2 - x - 6, with its lowest at x = 1/4
        var program = QuadraticProgram.Minimize(
            hessian: Matrix<double>.From([[2, 0], [0, 2]]), costs: [-2, -5], [AtMost([1, 1], 2)], lower: [0, 0]);

        AssertClose([0.25, 1.75], program.Position);
        Assert.Equal(-6.125, program.Value, 1e-14);

        // the slope of y is 2 * 1.75 - 5, and 1 more of the sum gives 1 more of y
        AssertClose([-1.5], program.ShadowPrices);
    }

    [Fact]
    public void Minimize_ForAPortfolio_FindsTheLeastRiskForAReturn()
    {
        var portfolio = QuadraticProgram.Minimize(
            2 * Covariance, [0, 0, 0, 0], [Exactly([1, 1, 1, 1], 1), AtLeast(Returns, 0.07)], lower: [0, 0, 0, 0]);

        // all four are above 0, so the two sums and the slopes give 6 equations. Solved in exact fractions
        AssertClose([1893 / 7732.0, 4232 / 25129.0, 31981 / 100516.0, 13499 / 50258.0], portfolio.Position);
        Assert.Equal(0.0001 * 5668475 / 100516, portfolio.Value, 1e-16);
        Assert.Equal(0.01 * 1166085 / 50258, portfolio.ShadowPrices[1], 1e-13);

        // the price is how fast the variance goes up with the return that is asked for
        var more = QuadraticProgram.Minimize(
            2 * Covariance, [0, 0, 0, 0], [Exactly([1, 1, 1, 1], 1), AtLeast(Returns, 0.0701)], lower: [0, 0, 0, 0]);
        Assert.Equal(portfolio.ShadowPrices[1], (more.Value - portfolio.Value) / 0.0001, 1e-3);
    }

    [Fact]
    public void Minimize_WhenProgramsAreRandom_AgreesWithTryingEverySetOfLimitsInFractions()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 1000; trial++)
        {
            // small whole numbers, so that many limits meet, many values stay the same along a line, and many programs
            // have no answer. The hessian is A * A^T, which bends down nowhere
            var (p, q) = (Row(), Row());
            var hessian = Matrix<double>.From([
                [p[0] * p[0] + q[0] * q[0], p[0] * p[1] + q[0] * q[1]],
                [p[0] * p[1] + q[0] * q[1], p[1] * p[1] + q[1] * q[1]]]);
            if (trial % 3 == 0) hessian = Matrix<double>.From([[p[0] * p[0], 0], [0, 0]]);
            var costs = Row();
            var count = random.Next(0, 6);
            LinearConstraint[] constraints = [.. Enumerable.Range(0, count).Select(_ => random.Next(3) switch
            {
                0 => AtMost(Row(), random.Next(-6, 13)),
                1 => AtLeast(Row(), random.Next(-6, 13)),
                _ => Exactly(Row(), random.Next(-6, 13))
            })];

            var expected = LowestInFractions(hessian, costs, constraints);

            if (expected is null)
            {
                var error = Assert.Throws<CalculationException>(
                    () => QuadraticProgram.Minimize(hessian, costs, constraints, lower: [0, 0], upper: [5, 5]));
                Assert.StartsWith("These cannot all be true", error.Message);
                continue;
            }

            var program = QuadraticProgram.Minimize(hessian, costs, constraints, lower: [0, 0], upper: [5, 5]);
            Assert.Equal(expected.Value.ToDouble(), program.Value, 1e-12);
            AssertIsLowest(program, hessian, costs, constraints, [0, 0], [5, 5]);
        }

        double[] Row() => [random.Next(-3, 4), random.Next(-3, 4)];
    }

    [Theory]
    [InlineData(1, 1e-4)]
    [InlineData(1, 1e-13)] // the variance over a minute, and less
    [InlineData(1e6, 1e-13)] // the inputs in a small unit
    [InlineData(1e-100, 1e100)]
    public void Minimize_ForManyShares_MeetsTheConditionsInAnyUnits(double unit, double size)
    {
        // with 20 days of 40 shares, some mixtures have no variance at all, and the smallest eigenvalues are 0
        var random = new Random(1);
        foreach (var days in new[] { 20, 100 })
        {
            var daily = Matrix<double>.Create(days, 40, (_, _) => random.NextDouble() - 0.5);
            var hessian = size / (unit * unit) * (daily.Transpose() * daily);
            var ones = Enumerable.Repeat(1 / unit, 40).ToArray();
            double[] returns = [.. ones.Select(one => one * random.NextDouble())];
            double[] firstNine = [.. ones[..9], .. new double[31]];
            LinearConstraint[] constraints = [Exactly(ones, 1), AtLeast(returns, 0.6), AtMost(firstNine, 0.1)];
            double[] upper = [.. ones.Select(_ => 0.2 * unit)];

            var program = QuadraticProgram.Minimize(hessian, new double[40], constraints, new double[40], upper);

            AssertIsLowest(program, hessian, new double[40], constraints, new double[40], upper);
        }
    }

    [Fact]
    public void Minimize_WhenOneCostIsTinyBesideAnother_StillLowersIt()
    {
        var both = QuadraticProgram.Minimize(Matrix<double>.Identity(2), [-1e12, -1], [], lower: [0, 0]);
        Assert.Equal([1e12, 1], both.Position.ToArray());

        // the second input is only linear, so it goes to its limit
        var squareAndLine = Matrix<double>.From([[1, 0], [0, 0]]);
        var straight = QuadraticProgram.Minimize(squareAndLine, [-1, -1e-12], [], lower: [0, 0], upper: [1, 1]);
        Assert.Equal([1, 1], straight.Position.ToArray());

        var error = Assert.Throws<CalculationException>(
            () => QuadraticProgram.Minimize(squareAndLine, [-1, -1e-12], [], lower: [0, 0]));
        Assert.Equal("The value can fall without end, as nothing stops input 1", error.Message);
    }

    [Fact]
    public void Minimize_WhenTheValueIsStraightAlongAPath_FollowsItWithoutEnd()
    {
        // along [0, 2, 1] the squares cancel, and it costs 2 * 8 - 21 = -5. Rounding must not stop that 1e16 away
        AssertNoEnd("inputs 1, 2", [[5, -3, 6], [-3, 2, -4], [6, -4, 8]], [-18, 8, -21], AtLeast([0, 3, 1], 6));

        // the second input is not squared, and the constraint only asks for more of it
        AssertNoEnd("input 1", [[6, 0, -4], [0, 0, 0], [-4, 0, 12]], [-17, -3, 3], AtLeast([1, 1, -1], 4));
        AssertNoEnd("input 2", [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [-15, -23, -6],
            AtLeast([3, 2, 3], 12), AtMost([1, 1, 0], 4));

        static void AssertNoEnd(
            string inputs, double[][] hessian, double[] costs, params LinearConstraint[] constraints)
        {
            var error = Assert.Throws<CalculationException>(
                () => QuadraticProgram.Minimize(Matrix<double>.From(hessian), costs, constraints, lower: [0, 0, 0]));
            Assert.Equal($"The value can fall without end, as nothing stops {inputs}", error.Message);
        }
    }

    [Fact]
    public void Minimize_WhenAnInputHasNoSquareAndNoCost_IsNotStoppedByRounding()
    {
        // z only helps with the constraints. Rounding of their prices is all that is left of its slope
        var hessian = Matrix<double>.From([[13, -6, 0], [-6, 16, 0], [0, 0, 0]]);
        LinearConstraint[] constraints =
            [AtLeast([1, -1, 3], 5), AtLeast([1, 2, 2], 7), AtMost([1, 1, -2], 2), AtLeast([1, -2, 0], 1)];

        var program = QuadraticProgram.Minimize(hessian, [-28, 2, 0], constraints, lower: [0, 0, 0], upper: [9, 9, 9]);

        // only x - 2y >= 1 holds it back. On x = 1 + 2y the slope along (2, 1) is 44y - 34, and any large z will do
        AssertClose([28.0 / 11, 17.0 / 22], program.Position.AsSpan()[..2]);
        AssertClose([0, 0, 0, 5.0 / 11], program.ShadowPrices.AsSpan());
    }

    [Fact]
    public void Minimize_WhenADepositHasNoRisk_PutsAllInTheDeposit()
    {
        // the least variance is 0. Rounding left 1e-17 of a share, and beside that its slope looked large
        AssertAllInDeposit([[0, 0, 0], [0, 0.08, 0.02], [0, 0.02, 0.045]], returns: [0.04, 0.01, 0.02], least: 0.01);

        // and here a price of 1e-49 was all that the deposit had
        AssertAllInDeposit(
            [[0, 0, 0], [0, 0.1352, 0.0151], [0, 0.0151, 0.1682]], returns: [0.08, 0.07, 0.08], least: 0.06);
        AssertAllInDeposit([[0, 0, 0], [0, 0.2738, 0], [0, 0, 0.08]], returns: [0.11, 0.08, 0.05], least: 0.05);

        static void AssertAllInDeposit(double[][] hessian, double[] returns, double least)
        {
            var portfolio = QuadraticProgram.Minimize(
                Matrix<double>.From(hessian), [0, 0, 0], [Exactly([1, 1, 1], 1), AtLeast(returns, least)],
                lower: [0, 0, 0]);

            AssertClose([1, 0, 0], portfolio.Position);
            Assert.Equal(0, portfolio.Value, 1e-15);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-34)] // what rounding leaves of the variance of equal returns
    [InlineData(1e-20)]
    [InlineData(1e-6)]
    public void Minimize_WhenADepositHasAlmostNoVariance_KeepsTheSharesAddingUpToOne(double variance)
    {
        var hessian = Matrix<double>.From([[8e-4, 2e-4, 0], [2e-4, 4e-4, 0], [0, 0, variance]]);

        var portfolio = QuadraticProgram.Minimize(
            hessian, [-9e-4, -7e-4, -2e-4], [Exactly([1, 1, 1], 1)], lower: [0, 0, 0]);

        // at 1/2 each the slopes of the shares are both -4e-4, and that of the deposit is -2e-4, so none goes there
        AssertClose([0.5, 0.5, 0], portfolio.Position);
        AssertClose([-4e-4], portfolio.ShadowPrices);
        Assert.Equal(-6e-4, portfolio.Value, 1e-16);
    }

    [Theory]
    [InlineData(1e-34)]
    [InlineData(1e-24)]
    [InlineData(1e-12)]
    public void Minimize_WhenTwoDepositsHaveAlmostNoVariance_StillSplitsThemByTheirVariances(double variance)
    {
        // the least v * x^2 + 3v * y^2 with x + y = 1 has the slopes 2vx and 6vy the same, so x is 3/4
        var hessian = Matrix<double>.From([[0.08, 0, 0], [0, 2 * variance, 0], [0, 0, 6 * variance]]);

        var portfolio = QuadraticProgram.Minimize(hessian, [0, 0, 0], [Exactly([1, 1, 1], 1)], lower: [0, 0, 0]);

        // the share gets about 2v / 0.08 of what the deposits do
        Assert.Equal(0, portfolio.Position[0], 1e-10);
        Assert.Equal(0.75, portfolio.Position[1], 1e-10);
        Assert.Equal(0.25, portfolio.Position[2], 1e-10);
    }

    [Theory]
    [InlineData(1e-34)]
    [InlineData(1e-26)]
    [InlineData(1e-20)]
    public void Minimize_WhenADepositJustPaysTheReturnAskedFor_PutsAllInTheDeposit(double variance)
    {
        // the least risk for a return of at least that of the deposit: a share of s adds about s^2, and saves almost 0
        var random = new Random(1);
        for (var trial = 0; trial < 300; trial++)
        {
            var (p, q) = (random.Next(1, 5), random.Next(-3, 4));
            var hessian = Matrix<double>.From([
                [p * p, p * q, 0], [p * q, q * q + random.Next(1, 9), 0], [0, 0, variance]]) / 1000;
            double[] returns = [random.Next(0, 10) / 100.0, random.Next(0, 10) / 100.0, random.Next(0, 10) / 100.0];

            var portfolio = QuadraticProgram.Minimize(
                hessian, [0, 0, 0], [Exactly([1, 1, 1], 1), AtLeast(returns, returns[2])], lower: [0, 0, 0]);

            AssertClose([0, 0, 1], portfolio.Position);
        }
    }

    [Fact]
    public void Minimize_ForRandomSharesAndADeposit_AgreesWithTryingEverySetOfLimitsInFractions()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 1200; trial++)
        {
            // the deposit is z = total - x - y. Put that in, and two inputs with whole numbers are left
            var variance = new[] { 0, 1e-34, 1e-20, 3 }[trial % 4];
            var v = (int)variance; // the others are too small to see in the value
            var (p, q) = (random.Next(1, 5), random.Next(-3, 4));
            var (a, b, c) = (p * p, p * q, q * q + random.Next(1, 9));
            var (total, least) = (random.Next(1, 6), random.Next(0, 13));
            double[] costs = [random.Next(-9, 3), random.Next(-9, 3), random.Next(-9, 3)];
            double[] returns = [random.Next(0, 4), random.Next(0, 4), random.Next(0, 4)];

            var expected = LowestInFractions(
                Matrix<double>.From([[a + v, b + v], [b + v, c + v]]),
                [costs[0] - costs[2] - v * total, costs[1] - costs[2] - v * total],
                [
                    AtMost([1, 1], total),
                    AtLeast([returns[0] - returns[2], returns[1] - returns[2]], least - returns[2] * total)
                ]);

            // an input in another unit is the same program, with other numbers
            double[] units = [.. costs.Select(_ => Math.Pow(10, trial % 3 * random.Next(-4, 5)))];
            double[][] whole = [[a, b, 0], [b, c, 0], [0, 0, variance]];
            var hessian = Matrix<double>.CreateSymmetric(3, (i, j) => whole[i][j] / (units[i] * units[j]));
            costs = PerUnit(costs);
            LinearConstraint[] constraints = [Exactly(PerUnit([1, 1, 1]), total), AtLeast(PerUnit(returns), least)];
            double[] upper = [.. units.Select(unit => 5 * unit)];

            if (expected is null)
            {
                Assert.Throws<CalculationException>(Minimize);
                continue;
            }

            var program = Minimize();
            var fixedPart = costs[2] * units[2] * total + v * total * total / 2.0;
            Assert.Equal(expected.Value.ToDouble() + fixedPart, program.Value, 1e-11);
            AssertIsLowest(program, hessian, costs, constraints, new double[3], upper);

            double[] PerUnit(double[] numbers) => [.. numbers.Zip(units, (number, unit) => number / unit)];

            QuadraticProgram Minimize() =>
                QuadraticProgram.Minimize(hessian, costs, constraints, new double[3], upper);
        }
    }

    [Fact]
    public void Minimize_WhenTheLowestPointIsOnAConstraint_FindsItWithAPriceOfZero()
    {
        // each square is 0 at its centre, so nothing is lower, and the constraint is just met there
        AssertFindsCentre(squares: (0.1, 0.1), centre: (0, 3), row: (2, 1));

        var random = new Random(1);
        for (var trial = 0; trial < 4000; trial++)
        {
            var squares = (random.Next(1, 10) / 10.0, random.Next(1, 10) / 10.0);
            AssertFindsCentre(squares, centre: (Whole(), Whole()), row: (Whole(), Whole()));
        }

        int Whole() => random.Next(-3, 4);

        static void AssertFindsCentre((double P, double Q) squares, (int X, int Y) centre, (int A, int B) row)
        {
            // p(x - centre)^2 has the second derivative 2p, and the slope -2p * centre at 0
            var (p, q) = squares;
            var program = QuadraticProgram.Minimize(
                Matrix<double>.From([[2 * p, 0], [0, 2 * q]]),
                [-2 * p * centre.X, -2 * q * centre.Y],
                [AtLeast([row.A, row.B], row.A * centre.X + row.B * centre.Y)],
                lower: []);

            AssertClose([centre.X, centre.Y], program.Position);
            AssertClose([0], program.ShadowPrices);
        }
    }

    [Theory]
    [InlineData(1e-8)]
    [InlineData(1e-10)]
    public void Minimize_WhenASlopeIsSmallBesideItsTerms_StillFollowsIt(double small)
    {
        // at (1, 0) the slope of y is 0.5 - 0.5 - small. Both slopes are 0 at y = small / 0.75 and x = 1 - y / 2
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[1, 0.5], [0.5, 1]]), [-1, -0.5 - small], [], lower: [0, 0]);

        Assert.Equal(1 - small / 1.5, program.Position[0], 1e-14);
        Assert.Equal(small / 0.75, program.Position[1], 1e-14);
    }

    [Fact]
    public void Minimize_WhenTheValueHardlyBends_StillStops()
    {
        // (x - y)^2 / 2 + e * (x^2 + y^2) / 2 - e * (x + y). Along x = y that is e * (x^2 - 2x), lowest at 1
        var e = Math.Pow(2, -40);
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[1 + e, -1], [-1, 1 + e]]), [-e, -e], [], lower: [0, 0]);

        AssertClose([1, 1], program.Position);
    }

    [Fact]
    public void Minimize_WhenFiveSquaresMeetOnAConstraint_FindsTheirCentre()
    {
        // each square is 0 at its centre, and there 2 * -3 + 1 + 2 * 2 + 2 * -3 - 3 * 0 = -7. The four that are free
        // are not quite at a slope of 0, and that counts for the fifth
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([
                [2, 0, 0, 0, 0], [0, 8, 0, 0, 0], [0, 0, 3, 0, 0], [0, 0, 0, 2, 0], [0, 0, 0, 0, 6]]),
            [6, -8, -6, 6, 0], [AtMost([2, 1, 2, 2, -3], -7)], lower: []);

        AssertClose([-3, 1, 2, -3, 0], program.Position);
    }

    [Fact]
    public void Minimize_WhenALargeInputHidesASmallSlope_StillFollowsIt()
    {
        // (x - y - 1)^2 / 2 - 1e-7z, where w is 1e9 and w + x - z = 1e9. So x is z, y follows at x - 1, and only the
        // limit of 10 stops z. The rounding of x beside 1e9 is about 1e-7, but the square is flat that way
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[0, 0, 0, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, 0, 0, 0]]),
            [0, -1, 1, -1e-7],
            [Exactly([1, 1, 0, -1], 1e9)],
            lower: [1e9, 0, -5, 0],
            upper: [1e9, 100, 100, 10]);

        AssertClose([1e9, 10, 9, 10], program.Position);
        Assert.Equal(-0.5 - 1e-6, program.Value, 1e-12);
    }

    [Fact]
    public void Minimize_WhenCostsAreTinyBesideASquare_StillTakesTheCheapest()
    {
        // 5000x^2 + 1e-6y + 3e-6z with x + y + z = 1e6 costs 1 with all in y, and 3 with all in z. An x of 1e-10
        // already has a slope of 1e-6, and beside 1e6 that is only rounding
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[10000, 0, 0], [0, 0, 0], [0, 0, 0]]),
            [0, 1e-6, 3e-6],
            [Exactly([1, 1, 1], 1e6), AtLeast([2, 2, 1], 1e6)],
            lower: [0, 0, 0]);

        Assert.Equal(1, program.Value, 1e-9);
        Assert.Equal(1e6, program.Position[1], 1e-6);
    }

    [Fact]
    public void Minimize_WhenASlopeIsJustAboveTheRounding_FollowsIt()
    {
        // x^2 / 2 + z^2 / 2 - 1e-10z, where w is 1000 and w + x - z = 1000. So x is z, and the slope 2z - 1e-10 is 0
        // at 5e-11. An x worked out beside 1000 is rounded by about 1e-13
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[0, 0, 0], [0, 1, 0], [0, 0, 1]]), [0, 0, -1e-10], [Exactly([1, 1, -1], 1000)],
            lower: [1000, 0, 0], upper: [1000, 10, 10]);

        Assert.Equal(5e-11, program.Position[1], 1e-12);
        Assert.Equal(5e-11, program.Position[2], 1e-12);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-9)]
    [InlineData(1e-12)]
    public void Minimize_WhenTheLowestPointIsJustBeyondAConstraint_StopsOnIt(double beyond)
    {
        // 0.1x^2 + 0.1(y - 3 + d)^2 with 2x + y >= 3. The way back from (0, 3 - d) is d / 5 times (2, 1)
        var program = QuadraticProgram.Minimize(
            0.2 * Matrix<double>.Identity(2), [0, -0.2 * (3 - beyond)], [AtLeast([2, 1], 3)], lower: []);

        // 3 is rounded by about 4e-16, and so is d
        Assert.Equal(0.4 * beyond, program.Position[0], 2e-15);
        Assert.Equal(3 - 0.8 * beyond, program.Position[1], 2e-15);
        Assert.Equal(0.04 * beyond, program.ShadowPrices[0], 2e-16);
        Assert.NotEqual(0, program.ShadowPrices[0]);
    }

    [Fact]
    public void Minimize_WhenOneInputHardlyBendsTheValue_GivesItWhatIsLeft()
    {
        // the first two are lowest at 1.5 and 0. The third would go on to 4, but only 4.5 - 1.5 = 3 is left. Its slope
        // there is 3e-12 - 4e-12, and the first gives way until its slope is the same
        var hessian = Matrix<double>.From([[1, 0, 0], [0, 1, 0], [0, 0, 1e-12]]);

        var program = QuadraticProgram.Minimize(
            hessian, [-1.5, 1, -4e-12], [AtMost([1, 1, 1], 4.5)], lower: [0, 0, 0]);

        AssertClose([1.5 - 1e-12, 0, 3 + 1e-12], program.Position);
        Assert.Equal(-1e-12, program.ShadowPrices[0], 1e-15);
    }

    [Fact]
    public void ShadowPrices_WhenALimitIsMetButDoesNotMatter_AreExactlyZero()
    {
        // without the constraint, the lowest is [2.2, 1.8], which is on it already. Rounding gave a price of 3e-16
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[6, -4, 0], [-4, 6, 0], [0, 0, 2]]), [-6, -2, 0], [AtMost([3, 3, 0], 12)],
            lower: [0, 0, 0], upper: [9, 9, 9]);

        AssertClose([2.2, 1.8, 0], program.Position);
        Assert.Equal(0, program.ShadowPrices[0]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-9)]
    public void Minimize_WhenTheSteepestStepsGoInACircle_FindsTheWayOut(double square)
    {
        // Chvatal's example, as in LinearProgramRoundingTests, and with small squares
        var program = QuadraticProgram.Minimize(
            square * Matrix<double>.Identity(5),
            [-10, 57, 9, 24, -1],
            [
                AtMost([0.5, -5.5, -2.5, 9, 0.1], 0),
                AtMost([0.5, -1.5, -0.5, 1, 0.5], 0),
                AtMost([1, 0, 0, 0, 1], 1),
                AtMost([4, 0.25, 1, 0.125, 8], 100)
            ],
            lower: new double[5],
            upper: [100, 100, 100, 100, 0]);

        AssertClose([1, 0, 1, 0, 0], program.Position);
        Assert.Equal(square - 1, program.Value, 1e-12);
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyTheSame_StillFindsTheLowest()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 300; trial++)
        {
            var root = Matrix<double>.Create(5, 3, (_, _) => Next());
            var hessian = root.Transpose() * root;
            hessian = (hessian + hessian.Transpose()) / 2;
            double[] costs = [10 * Next(), 10 * Next(), 10 * Next()];

            // two sums that differ by 1e-6 to 1e-12 of themselves, and a third
            var difference = Math.Pow(10, -6 - trial % 7);
            double[] row = [Next(), Next(), Next()];
            double[] almost = [.. row.Select(factor => factor + difference * Next())];
            LinearConstraint[] constraints =
                [AtLeast(row, 1), AtLeast(almost, 1 + difference * Next()), AtMost([1, Next(), Next()], 3)];

            var program = QuadraticProgram.Minimize(hessian, costs, constraints, lower: [-9, -9, -9], upper: [9, 9, 9]);

            AssertIsLowest(program, hessian, costs, constraints, [-9, -9, -9], [9, 9, 9]);
        }

        double Next() => 2 * random.NextDouble() - 1;
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenRoundingPutsAnInputBeyondItsLimit_GoesBackAndFindsTheLowest(double unit)
    {
        // each input alone is lowest at 5/3, 8/3, 3/2 and -3, which is below 0. The sums are then 0.983, 0.983, -0.433
        // and 0.8, so no constraint matters. On the way the last input went to -0.94, and was only set to 0
        AssertFinds([5 / 3.0, 8 / 3.0, 1.5, 0], -259 / 12.0, [3, 3, 6, 1], [-5, -8, -9, 3],
            [-0.7, 0.3, 0.9, -0.3], [-0.7, 0.30000000002, 0.9, -0.3], [8e-8, -0.5, 0.6, 0.7], [-0.3, 0.6, -0.2, -0.7]);

        // with a price of p, the slopes are 0 at y = (7 + 0.4p) / 4, z = 2 + 0.8p / 3 and w = -1 - 0.9p, so the
        // constraint on 0.4y + 0.8z - 0.9w gives p = -60/29. The first answer broke it by 23%
        AssertFinds([0, 179 / 116.0, 42 / 29.0, 25 / 29.0], -2401 / 232.0, [7, 4, 3, 1], [1, -7, -6, 1],
            [-0.4, 0.6, 8e-6, -0.4], [0.7, 0.4, 0.8, -0.9], [0.7, 0.4, 0.8, -0.899999999996]);

        void AssertFinds(double[] position, double value, double[] squares, double[] costs, params double[][] rows)
        {
            var program = QuadraticProgram.Minimize(
                Matrix<double>.CreateSymmetric(4, (i, j) => i == j ? squares[i] / (unit * unit) : 0),
                [.. costs.Select(cost => cost / unit)],
                [.. rows.Select(row => AtMost([.. row.Select(factor => factor / unit)], 1))],
                lower: new double[4],
                upper: [9 * unit, 9 * unit, 9 * unit, 9 * unit]);

            // the two rows are 4e-12 apart, so the first is off by as much
            for (var i = 0; i < 4; i++) Assert.Equal(position[i], program.Position[i] / unit, 1e-11);
            Assert.Equal(value, program.Value, 1e-11);
        }
    }

    [Fact]
    public void Minimize_WhenRoundingPutsAnInputAboveItsUpperLimit_GoesBackAndFindsTheLowest()
    {
        // at (6, 5, 5/4, 3/4) the slopes are -3, -7/2, -1/2 and 3/8. That is 1 times the first row, and -3 and -4 more
        // for the inputs at their upper limits. The second row is nearly the first with a minus, and has no price
        var program = QuadraticProgram.Minimize(
            Matrix<double>.From([[25, -11, 14, 8], [-11, 25, -7, 13], [14, -7, 21, -1], [8, 13, -1, 24.5]]),
            [-121.5, -63.5, -75, -129.75],
            [
                Exactly([0, 0.5, -0.5, 0.375], 2.15625),
                AtMost([6.821210263296962E-13, -0.5, 0.5, -0.375], -2.1562499999954525)
            ],
            lower: new double[4], upper: [6, 5, 7, 7]);

        double[] position = [6, 5, 1.25, 0.75];
        for (var i = 0; i < 4; i++) Assert.Equal(position[i], program.Position[i], 1e-9);
        Assert.Equal(-40749 / 64.0, program.Value, 1e-9);
    }

    [Fact]
    public void Minimize_WhenASumWithAPriceIsOffItsLimit_ThrowsOrIsRight()
    {
        // at (9/4, 15/4, 5, 0, 0) the slopes are 15/16, -9/8, -21/16, 55/16 and 35/8, to 1e-11. That is -3/2 times the
        // last row, and 4 more for each input at 0. The rows are nearly 1, 3 and 1 times the same
        QuadraticProgram? program = null;
        var error = Record.Exception(() => program = QuadraticProgram.Minimize(
            Matrix<double>.From([
                [19.5, 9, 9, 8, 18], [9, 19.5, -4, 14, 3], [9, -4, 23, -3, 10], [8, 14, -3, 23.5, -1],
                [18, 3, 10, -1, 26]]),
            [-121.6875, -74.50000000000728, -121.56250000000364, -52.0625, -97.375],
            [
                AtMost([-0.625, 0.750000000007276, 0.875000000003638, 0.375, -0.25], 5.781250000045475),
                AtMost([-1.875, 2.2499999403953552, 2.625, 1.125, -0.75], 17.343749806284904),
                Between([-0.625, 0.75, 0.875, 0.375, -0.25], 4.78125, 5.78125)
            ],
            lower: new double[5], upper: [7, 5, 5, 7, 5]));

        // without the check of the prices, an input was off by 2e-4. The last digit decides if an answer can be found
        if (error is not null)
        {
            Assert.IsType<CalculationException>(error);
            return;
        }

        double[] position = [2.25, 3.75, 5, 0, 0];
        for (var i = 0; i < 5; i++) Assert.Equal(position[i], program!.Position[i], 1e-6);
        Assert.Equal(-37429 / 64.0, program!.Value, 1e-6);
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyTheSame_DoesNotRefuseWhatIsOnlyRounded()
    {
        // without the constraints on 0.4x + 0.3y - 0.15z and 0.2x + 0.4y + 0.15z, x and y would be 2 and 8. Both hold,
        // with prices of -10 and -10, and then z has a slope of exactly 0
        var first = QuadraticProgram.Minimize(
            Matrix<double>.From([[4, 0, 0], [0, 1, 0], [0, 0, 7]]), [-8, -8, 0],
            [
                AtMost([0.4000000000014, 0.3000000000014, -0.15], 0.5), AtMost([0.1, 0.9, 0], 1),
                AtMost([0.8, 0.6, -0.3], 1), AtMost([-0.8, 0, 1e-9], 1), AtMost([0.4, 0.8, 0.3], 1),
                AtMost([0.1999999999997, 0.4, 0.15], 0.5)
            ],
            lower: [0, 0, 0], upper: [9, 9, 9]);
        AssertNear([0.5, 1, 0], -11, first);

        // at (0, 0, 2, 1) the slopes are 2.4, -0.9, 0.8 and -0.6. That is -1 times the row, and 3 more for the first,
        // which is at 0. On the way the table is off by 1e-7
        var second = QuadraticProgram.Minimize(
            Matrix<double>.From([[11, 2, -2, 3], [2, 3, 0, 1], [-2, 0, 14, 2], [3, 1, 2, 7]]),
            [3.4, -1.9, -29.2, -11.6],
            [
                AtMost([0.6000000002, 0.9, -0.7999999998, 0.5999999998], -0.9999999998000001),
                AtMost([0.6, 0.9, -0.8, 0.6], -1), AtMost([1, 1, 1, 1], 4)
            ],
            lower: new double[4], upper: [9, 9, 9, 9]);
        AssertNear([0, 0, 2, 1], -34.5, second);

        static void AssertNear(double[] position, double value, QuadraticProgram program)
        {
            for (var i = 0; i < position.Length; i++) Assert.Equal(position[i], program.Position[i], 1e-9);
            Assert.Equal(value, program.Value, 1e-9);
        }
    }

    [Fact]
    public void Minimize_WhenConstraintsAreNearlyTheSame_FindsAPositionKnownBeforehand()
    {
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 1000; trial++)
        {
            // choose the position, the limits that hold it and their prices, and then the costs that make the slopes
            // fit: H * x + c = price * row, and a push of at least 0 for an input that is at 0
            double[] position = [.. Enumerable.Range(0, 4).Select(_ => (double)Math.Max(0, random.Next(-3, 6)))];
            var root = Matrix<double>.Create(4, 4, (_, _) => random.Next(-2, 3));
            var hessian = root.Transpose() * root + Matrix<double>.Identity(4);
            double[] row = [.. position.Select(_ => random.Next(-9, 10) / 10.0)];
            var difference = Math.Pow(10, -6 - trial % 5);
            double[] almost = [.. row.Select(factor => factor + difference * random.Next(-3, 4))];
            var price = -random.Next(0, 6);
            var slopes = hessian * Vector<double>.From(position);
            double[] costs = [.. position.Select(
                (x, i) => price * row[i] - slopes[i] + (x == 0 ? random.Next(0, 4) : 0))];
            LinearConstraint[] constraints =
            [
                AtMost(almost, Sum(almost) + (trial % 3 == 0 ? difference : 0)), AtMost(row, Sum(row)),
                AtMost([1, 1, 1, 1], position.Sum() + 1)
            ];

            QuadraticProgram? program = null;
            var error = Record.Exception(() =>
                program = QuadraticProgram.Minimize(hessian, costs, constraints, new double[4], upper: [9, 9, 9, 9]));

            if (error is not null)
            {
                Assert.IsType<CalculationException>(error);
                refused++;
                continue;
            }

            // where both of the pair hold it, the last digits of their limits are divided by the difference
            var lowest = Vector<double>.From(position);
            Assert.Equal(lowest.Dot(slopes) / 2 + lowest.Dot(Vector<double>.From(costs)), program!.Value, 1e-7);
            for (var i = 0; i < 4; i++) Assert.Equal(position[i], program.Position[i], 1e-14 / difference);

            double Sum(double[] factors) => factors.Zip(position, (factor, x) => factor * x).Sum();
        }

        // where both of the pair hold the position, their prices can be lost in rounding. The last digit decides which,
        // and another processor may add up in another order. That moves the number, which is about 37, by a few
        Assert.InRange(refused, 25, 45);
    }

    [Fact]
    public void Minimize_WhenFactorsOfAConstraintAreFarApart_FindsTheLowest()
    {
        // each constraint hardly matters. Where 5e-9 counted as much as 30000, the first answer was 38% off
        // the positions are from exact fractions in Python
        var first = Matrix<double>.From([[9, 4, 3], [4, 8, 4], [3, 4, 9]]);
        AssertClose([1.0 / 7, 19.0 / 28, 0], Position(first, [-4, -6, -2], AtLeast([0, 30000, 5e-9], 8e-9)));

        var second = Matrix<double>.From([[10, 6, 0], [6, 8, 4], [0, 4, 5]]);
        AssertClose([0.9, 0, 0.8], Position(second, [-9, -4, -4], AtLeast([300000, 0, 1e-8], 240000)));

        static ReadOnlySpan<double> Position(Matrix<double> hessian, double[] costs, LinearConstraint constraint) =>
            QuadraticProgram.Minimize(hessian, costs, [constraint], lower: [0, 0, 0]).Position.AsSpan();
    }

    [Fact]
    public void Minimize_WhenTheTableHasLostTheAnswer_ThrowsAndNeverGivesAWrongOne()
    {
        // to stay on the limit, 1 more of y takes 3e11 of z, and rounding of that hides that y should go up to 1/2
        var hessian = Matrix<double>.From([[9, 2, -2], [2, 10, 0], [-2, 0, 8]]);

        var error = Assert.Throws<CalculationException>(() => QuadraticProgram.Minimize(
            hessian, [3, -5, -8], [AtLeast([300000, 100000, 3e-7], 3e-7)], lower: [0, 0, 0]));

        Assert.StartsWith("No answer was found, because rounding became too large", error.Message);

        // two constraints that are nearly the same had prices of 2e12 and -2e12, which hid that (0, 3, 0) is not the
        // lowest. The value there is 25.5, and 1.68 is possible
        hessian = Matrix<double>.From([[2, -1, -3], [-1, 5, 2], [-3, 2, 9]]);
        LinearConstraint[] constraints =
        [
            AtMost([0.9, 0.5, 0.8], 1.5), AtMost([0.7, 7e-7, 0.4], 1), AtMost([0.7, 4e-7, 0.9], 1),
            AtMost([0.4, -0.6, 0.2], 1), AtLeast([0.900000000005, 0.5, 0.8], 1.5)
        ];
        Assert.Throws<CalculationException>(
            () => QuadraticProgram.Minimize(hessian, [1, 1, -4], constraints, lower: [0, 0, 0], upper: [9, 9, 9]));
    }

    [Fact]
    public void Minimize_WhenManyConstraintsAreNearlyTheSame_IsRightToTheLastDigitsInAllButAFew()
    {
        // three pairs that differ by 1e-5 to 1e-13 leave few digits. But x = 0 keeps every limit, and the squares stop
        // the fall, so each of these has a lowest point
        var random = new Random(1);
        var (right, off, refused) = (0, 0, 0);
        for (var trial = 0; trial < 1500; trial++)
        {
            var root = Matrix<double>.Create(11, 8, (_, _) => Next());
            var hessian = root.Transpose() * root;
            hessian = (hessian + hessian.Transpose()) / 2;
            double[] costs = [.. Enumerable.Range(0, 8).Select(_ => 10 * Next())];
            var constraints = Enumerable.Range(0, 3).SelectMany(_ =>
            {
                var difference = Math.Pow(10, -5 - 8 * random.NextDouble());
                double[] row = [.. Enumerable.Range(0, 8).Select(_ => Next())];
                double[] almost = [.. row.Select(factor => factor + difference * Next())];
                return new[] { AtMost(row, 1), AtMost(almost, 1 + difference * Next()) };
            }).ToArray();
            double[] lower = new double[8], upper = [.. Enumerable.Repeat(9.0, 8)];

            QuadraticProgram program;
            try
            {
                program = QuadraticProgram.Minimize(hessian, costs, constraints, lower, upper);
            }
            catch (CalculationException error)
            {
                Assert.StartsWith("No answer was found, because rounding became too large", error.Message);
                refused++;
                continue;
            }

            // every answer has to keep the limits and be the lowest to 1e-9 of the terms. It counts as right if it does
            // so to the last digits, in sums that are not rounded. The others break a limit by 1e-14 to 1e-9
            AssertIsLowest(program, hessian, costs, constraints, lower, upper);
            var plain = new QuadraticCase(
                [.. Enumerable.Range(0, 8).Select(i => hessian.Row(i).ToArray())], costs,
                [.. constraints.Select(row => new Row([.. row.Factors], row.Lower, row.Upper))], lower, upper);
            if (OptimalityJudge.FaultOf(plain, program) is null) right++;
            else off++;
        }

        // at most, as the last digits differ from one processor to another, and with them which of these are right
        Assert.InRange(refused, 0, 1);
        Assert.InRange(off, 0, 9);
        Assert.Equal(1500, right + off + refused);

        double Next() => 2 * random.NextDouble() - 1;
    }

    [Fact]
    public void Minimize_WhenNothingIsSquared_AgreesWithLinearProgram()
    {
        LinearConstraint[] constraints = [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18), AtMost([0, 0], 1)];

        var linear = LinearProgram.Minimize([-3, -5], constraints, lower: [0, 0]);
        var quadratic = QuadraticProgram.Minimize(new Matrix<double>(2, 2), [-3, -5], constraints, lower: [0, 0]);

        AssertClose(linear.Position, quadratic.Position);
        AssertClose(linear.ShadowPrices, quadratic.ShadowPrices);
        Assert.Equal(-36, quadratic.Value, 1e-12);
    }

    [Fact]
    public void Minimize_WhenRandomProgramsHaveNoSquares_AgreesWithLinearProgram()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            // (1, 1, 1, 1) keeps every limit, so there is always an answer
            LinearConstraint[] constraints = [.. Enumerable.Range(0, trial % 6).Select(_ =>
            {
                var row = Row();
                return AtMost(row, row.Sum() + random.Next(0, 4));
            })];
            var costs = Row();

            var linear = LinearProgram.Minimize(costs, constraints, new double[4], upper: [5, 5, 5, 5]);
            var quadratic = QuadraticProgram.Minimize(
                new Matrix<double>(4, 4), costs, constraints, new double[4], upper: [5, 5, 5, 5]);

            Assert.Equal(linear.Value, quadratic.Value, 1e-12);
        }

        double[] Row() => [random.Next(-3, 4), random.Next(-3, 4), random.Next(-3, 4), random.Next(-3, 4)];
    }

    [Fact]
    public void Minimize_WhenACurveMayOnlyRise_AveragesWhatFalls()
    {
        // the closest curve to 1, 3, 2, 6, 5, 4 that never falls. Values that would fall become their average, which is
        // the known answer of isotonic regression. The distance is the sum of (x - y)^2 = x^2 - 2xy + y^2
        double[] y = [1, 3, 2, 6, 5, 4];
        LinearConstraint[] rises = [.. Enumerable.Range(0, 5).Select(i =>
            AtLeast([.. Enumerable.Range(0, 6).Select(j => j == i ? -1.0 : j == i + 1 ? 1 : 0)], 0))];

        var curve = QuadraticProgram.Minimize(
            2 * Matrix<double>.Identity(6), [.. y.Select(value => -2 * value)], rises, lower: []);

        AssertClose([1, 2.5, 2.5, 5, 5, 5], curve.Position);
    }

    [Fact]
    public void Minimize_WhenThereIsNoAnswer_SaysWhy()
    {
        var hessian = Matrix<double>.From([[2, 0], [0, 0]]);

        AssertThrows("These cannot all be true at once: constraints[0], [1]",
            hessian, [0, 0], [AtLeast([1, 1], 3), AtMost([1, 1], 2)], [0, 0]);
        AssertThrows("The value can fall without end, as nothing stops input 1", hessian, [0, -1], [], [0, 0]);
        AssertThrows("hessian[1, 1] is -1E-11", Matrix<double>.From([[1, 0], [0, -1e-11]]), [0, 0], [], [-1, -1]);
        AssertThrows("hessian[0, 0] is 0, and the rest of its row is not",
            Matrix<double>.From([[0, 1], [1, 0]]), [0, 0], [], [0, 0]);

        // x^2 / 2 + xy + 0.49999 * y^2 falls along x = -y, although it bends up in x and in y
        AssertThrows("bends down in some direction", Matrix<double>.From([[1, 1], [1, 0.99999]]), [0, 0], [], [0, 0]);

        static void AssertThrows(
            string message, Matrix<double> hessian, double[] costs, LinearConstraint[] constraints, double[] lower) =>
            Assert.Contains(message, Assert.Throws<CalculationException>(
                () => QuadraticProgram.Minimize(hessian, costs, constraints, lower)).Message);
    }

    [Theory]
    [InlineData(0.999999, 0.999995)]
    [InlineData(0.999995, 0.999999)]
    [InlineData(0.999997, 0.999997)]
    public void Minimize_WhenTheHalvesDifferByRounding_FindsTheLowestOfTheirMean(double above, double below)
    {
        // x^2 / 2 + y^2 / 2 + m * x * y - x - 2y, where 2m is above + below. Both slopes are 0 at
        // x = (1 - 2m) / (1 - m^2) and y = (2 - m) / (1 - m^2), and the value there is -(x + 2y) / 2
        var program = QuadraticProgram.Minimize(Matrix<double>.From([[1, above], [below, 1]]), [-1, -2], [], []);

        const double m = 0.999997;
        var (x, y) = ((1 - 2 * m) / (1 - m * m), (2 - m) / (1 - m * m));
        Assert.Equal(x, program.Position[0], 1e-4);
        Assert.Equal(y, program.Position[1], 1e-4);
        Assert.Equal(-(x + 2 * y) / 2, program.Value, 1e-4);
    }

    [Fact]
    public void Minimize_WhenRandomHalvesDifferByRounding_MeetsTheConditionsOfTheirMean()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 500; trial++)
        {
            // whole numbers, and a little on the diagonal, so that some of them hardly bend
            var root = Matrix<double>.Create(3, 3, (_, _) => random.Next(-2, 3));
            var mean = root.Transpose() * root + Math.Pow(10, -trial % 6) * Matrix<double>.Identity(3);
            var share = 6e-6 * random.NextDouble();
            var hessian = Matrix<double>.Create(3, 3, (i, j) =>
                mean[i, j] + Math.Sign(i - j) * share / 2 * Math.Sqrt(mean[i, i] * mean[j, j]));
            double[] costs = [random.Next(-9, 10), random.Next(-9, 10), random.Next(-9, 10)];
            LinearConstraint[] constraints = [AtMost([1, random.Next(-3, 4), random.Next(-3, 4)], 2)];

            var program = QuadraticProgram.Minimize(hessian, costs, constraints, [0, 0, 0], [1e4, 1e4, 1e4]);

            AssertIsLowest(program, mean, costs, constraints, [0, 0, 0], [1e4, 1e4, 1e4]);
            var expected = program.Position.Dot(mean * program.Position) / 2
                + Vector<double>.From(costs).Dot(program.Position);
            Assert.Equal(expected, program.Value, 1e-9 * (1 + Math.Abs(expected)));
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenTheHalvesDifferByMore_Throws(double size)
    {
        // they may differ by the cube root of 2^-52, which is 6.06e-6, of the size of the diagonal
        QuadraticProgram.Minimize(WithHalves(0.5, 0.5 + 6.05e-6), [-size, -size], [], []);
        Assert.Throws<ArgumentException>(
            () => QuadraticProgram.Minimize(WithHalves(0.5, 0.5 + 6.07e-6), [-size, -size], [], []));

        // x^2 / 2 + y^2 / 2 + m * x * y bends down where m is above 1, and that is the mean, and not one of the halves
        AssertClose([0.5, 0.5], QuadraticProgram.Minimize(
            WithHalves(1 - 1e-6, 1 + 1e-6), [-size, -size], [Exactly([1, -1], 0)], []).Position);
        foreach (var (above, below) in new[] { (1 - 1e-6, 1 + 3e-6), (1 + 3e-6, 1 - 1e-6) })
        {
            var error = Assert.Throws<CalculationException>(
                () => QuadraticProgram.Minimize(WithHalves(above, below), [-size, -size], [], []));
            Assert.Contains("bends down in some direction", error.Message);
        }

        Matrix<double> WithHalves(double above, double below) =>
            size * Matrix<double>.From([[1, above], [below, 1]]);
    }

    [Fact]
    public void Minimize_WhenAnArgumentIsNotValid_SaysWhichOne()
    {
        var hessian = Matrix<double>.Identity(2);

        AssertNames("costs", hessian, [], [], [0, 0]);
        AssertNames("costs", hessian, [1, double.NaN], [], [0, 0]);
        AssertNames("hessian", null!, [1, 1], [], [0, 0]);
        AssertNames("hessian", Matrix<double>.Identity(3), [1, 1], [], [0, 0]);
        AssertNames("hessian", Matrix<double>.From([[1, 0.5], [0, 1]]), [1, 1], [], [0, 0]);
        AssertNames("hessian", Matrix<double>.From([[1, 0], [0, Infinity]]), [1, 1], [], [0, 0]);
        AssertNames("constraints", hessian, [1, 1], [AtMost([1], 1)], [0, 0]);
        AssertNames("lower", hessian, [1, 1], [], [0]);

        static void AssertNames(
            string name, Matrix<double> hessian, double[] costs, LinearConstraint[] constraints, double[] lower) =>
            Assert.Equal(name, Assert.ThrowsAny<ArgumentException>(
                () => QuadraticProgram.Minimize(hessian, costs, constraints, lower)).ParamName);
    }

    /// <summary>
    /// Checks the conditions of Karush, Kuhn and Tucker, which only the lowest point meets if the value bends down
    /// nowhere: the slope of each input is what the prices explain, or the input is on a limit and is held there.
    /// </summary>
    private static void AssertIsLowest(
        QuadraticProgram program,
        Matrix<double> hessian,
        double[] costs,
        LinearConstraint[] constraints,
        double[] lower,
        double[] upper)
    {
        // rounding depends on the size of the terms, so add those up too
        var x = program.Position;
        var slopes = (hessian * x + Vector<double>.From(costs)).ToArray();
        double[] sizes = [.. slopes.Select((_, i) =>
            Math.Abs(costs[i]) + Enumerable.Range(0, x.Length).Sum(j => Math.Abs(hessian[i, j] * x[j])))];

        for (var k = 0; k < constraints.Length; k++)
        {
            var (factors, price) = (constraints[k].Factors.ToArray(), program.ShadowPrices[k]);
            var sum = factors.Zip(x.ToArray(), (factor, value) => factor * value).Sum();
            var room = 1e-9 * factors.Zip(x.ToArray(), (factor, value) => Math.Abs(factor * value)).Sum() + 1e-15;
            Assert.InRange(sum, constraints[k].Lower - room, constraints[k].Upper + room);

            // only a limit that holds the answer back has a price: above 0 for the lower one, and below for the upper
            if (price != 0) Assert.Equal(price > 0 ? constraints[k].Lower : constraints[k].Upper, sum, room);
            for (var i = 0; i < x.Length; i++)
            {
                slopes[i] -= price * factors[i];
                sizes[i] += Math.Abs(price * factors[i]);
            }
        }

        for (var i = 0; i < x.Length; i++)
        {
            Assert.InRange(x[i], lower[i], upper[i]);
            if (Math.Abs(slopes[i]) <= 1e-9 * sizes[i] + 1e-12 * sizes.Max()) continue;
            Assert.Equal(slopes[i] > 0 ? lower[i] : upper[i], x[i]);
        }
    }

    /// <summary>
    /// The lowest value of two inputs from 0 to 5, or null if no point keeps every limit. It is where the slopes are 0,
    /// or where they are 0 along one limit, or at a corner. So try all of those that keep the limits.
    /// </summary>
    private static Fraction? LowestInFractions(Matrix<double> hessian, double[] costs, LinearConstraint[] constraints)
    {
        // each limit is a * x + b * y <= c
        List<(Fraction A, Fraction B, Fraction C)> limits = [(-1, 0, 0), (0, -1, 0), (1, 0, 5), (0, 1, 5)];
        foreach (var constraint in constraints)
        {
            var (a, b) = ((long)constraint.Factors[0], (long)constraint.Factors[1]);
            if (double.IsFinite(constraint.Upper)) limits.Add((a, b, (long)constraint.Upper));
            if (double.IsFinite(constraint.Lower)) limits.Add((-a, -b, -(long)constraint.Lower));
        }

        Fraction h = (long)hessian[0, 0], k = (long)hessian[0, 1], l = (long)hessian[1, 1];
        Fraction c = (long)costs[0], d = (long)costs[1];

        // two equations at a time: both slopes, the slope along a limit with the limit, or two limits
        var slopes = new[] { (h, k, -c), (k, l, -d) };
        var along = limits.Select(limit =>
            ((limit.B * h - limit.A * k, limit.B * k - limit.A * l, limit.A * d - limit.B * c), limit));
        var pairs = limits.SelectMany(p => limits.Select(q => (p, q))).Concat(along).Append((slopes[0], slopes[1]));

        Fraction? lowest = null;
        foreach (var ((a, b, right), (e, f, otherRight)) in pairs)
        {
            var determinant = a * f - b * e;
            if (determinant == 0) continue;
            var x = (right * f - b * otherRight) / determinant;
            var y = (a * otherRight - right * e) / determinant;
            if (limits.Any(limit => limit.A * x + limit.B * y > limit.C)) continue;

            var value = (h * x * x + 2 * k * x * y + l * y * y) / 2 + c * x + d * y;
            if (lowest is null || value < lowest) lowest = value;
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
