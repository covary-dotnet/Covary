using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>Portfolios where one asset is cash, which has no risk or nearly none.</summary>
public class QuadraticCashTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WhenCashPaysLessThanWanted_BuysOnlyAsMuchRiskAsNeeded()
    {
        // cash pays 1% and a fund 5%. For 3% half of the money goes into the fund, and there is nothing to choose
        var portfolio = QuadraticProgram.Minimize(
            2 * Matrix<double>.From([[0.04, 0], [0, 0]]), [0, 0],
            [Exactly([1, 1], 1), AtLeast([0.05, 0.01], 0.03)], lower: [0, 0]);

        Assert.Equal(0.5, portfolio.Position[0], 1e-15);
        Assert.Equal(0.5, portfolio.Position[1], 1e-15);
        Assert.Equal(0.04 * 0.5 * 0.5, portfolio.Value, 1e-17);

        // 1% more takes 1/4 more of the fund s, and the derivative of 0.04 * s^2 is 0.04 there: 0.04 * 1/4 for 0.01
        Assert.Equal(1, portfolio.ShadowPrices[1], 1e-14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-34)]
    [InlineData(1e-27)]
    [InlineData(1e-20)]
    public void Minimize_WhenCashJustPaysTheReturnAskedFor_PutsAllInCash(double variance)
    {
        // 0.07 * 1000 is not quite 70 in doubles, so the cash can miss the return by a last digit
        foreach (var money in new[] { 1, 250, 1000, 73211.55, 1e6, 1e9 })
            for (var percent = 1; percent <= 12; percent++)
            {
                var paid = percent / 100.0;
                var program = new QuadraticCase(
                    WithCash(variance), [0, 0, 0, 0],
                    [new Row([1, 1, 1, 1], money, money), new Row([0.02, 0.11, 0.05, paid], paid * money, Infinity)],
                    [0, 0, 0, 0], [money, money, money, money]);

                var shares = QuadraticAssert.Solves(program).Position;

                Assert.InRange(shares.AsSpan()[..3].ToArray().Sum(), 0, 2e-15 * money);
                Assert.Equal(money, shares[3], 2e-15 * money);
            }
    }

    [Theory]
    [InlineData(2957, 0.093, 0.094, 277.958)]
    [InlineData(569200000, 0.069, 0.071, 40413200)]
    public void Minimize_WhenOnlyAllInCashPaysEnough_PutsAllInCash(
        double money, double share, double cash, double wanted)
    {
        // nothing pays more than cash, and cash pays just what is asked for. In fractions 0.094 * 2957 is 3e-14 less
        // than the double 277.958, so no position is quite right. That is rounding, and no reason to refuse
        foreach (var variance in new[] { 0, 1e-34, 1e-20 })
        {
            var program = new QuadraticCase(
                [[0.0506, 0], [0, variance]], [0, 0],
                [new Row([1, 1], money, money), new Row([share, cash], wanted, Infinity)], [0, 0], [money, money]);

            var shares = QuadraticAssert.Solves(program).Position;

            Assert.Equal(money, shares[1], 2e-15 * money * cash / (cash - share));
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e6)]
    [InlineData(1e9)]
    public void Minimize_WhenCashMissesTheReturnByALittle_BuysThatLittle(double money)
    {
        // a miss of m has to come from the asset that pays 0.11, as cash pays 0.06 and the others less. 1e-13 is a
        // hundred times what 0.06 and the money are rounded by
        foreach (var miss in new[] { 1e-13, 1e-9, 1e-4, 0.03 })
            foreach (var variance in new[] { 0, 1e-34, 1e-20, 1e-12, 1e-6 })
            {
                var program = new QuadraticCase(
                    WithCash(variance), [0, 0, 0, 0],
                    [new Row([1, 1, 1, 1], money, money),
                        new Row([0.02, 0.11, 0.05, 0.06], (0.06 + miss) * money, Infinity)],
                    [0, 0, 0, 0], [money, money, money, money]);

                var shares = QuadraticAssert.Solves(program).Position;

                // the third pays less than cash and is only worth it to lower the risk of the second
                Assert.True(shares[1] * 0.05 >= 0.99 * miss * money, $"{shares[1]:R} for a miss of {miss}");
            }
    }

    [Fact]
    public void Minimize_ForEveryVarianceOfCash_FindsTheLeastRisk()
    {
        // a return below, at and above that of cash
        foreach (var power in Enumerable.Range(6, 29).Select(power => -power).Append(-400)) // 1e-400 is 0
            foreach (var wanted in new[] { 0.03, 0.06, 0.08 })
            {
                var variance = Math.Pow(10, power);
                var program = new QuadraticCase(
                    WithCash(variance), [0, 0, 0, 0],
                    [new Row([1, 1, 1, 1], 1, 1), new Row([0.02, 0.11, 0.05, 0.06], wanted, Infinity)],
                    [0, 0, 0, 0], [1, 1, 1, 1]);
                QuadraticAssert.Solves(program, ExactAnswer.Of(program), compare: false);
            }
    }

    [Fact]
    public void Minimize_WithTwoKindsOfCash_SharesThemByTheirVariancesOrCosts()
    {
        // the derivatives v * x and 3v * y are the same where x is three times y
        foreach (var variance in new[] { 1e-30, 1e-20, 1e-8 })
        {
            var split = QuadraticAssert.Solves(new(
                [[0.08, 0, 0], [0, variance, 0], [0, 0, 3 * variance]], [0, 0, 0], [new Row([1, 1, 1], 1, 1)],
                [0, 0, 0], [1, 1, 1])).Position;
            Assert.Equal(3, split[1] / split[2], 1e-10);
        }

        // without any variance the cheaper one takes all, however small the fee. Without a fee either is right
        foreach (var fee in new[] { 1e-3, 1e-12 })
            Assert.Equal([0, 1000, 0], QuadraticAssert.Solves(With([fee, 0, fee], lower: 0)).Position.ToArray());
        QuadraticAssert.Solves(With([0, 0, 0], lower: 0));

        // where one kind can be borrowed, and the other costs less, that is done as far as it is allowed
        Assert.Equal([0, -500, 1500], QuadraticAssert.Solves(With([1, 0.02, 0.01], lower: -500)).Position.ToArray());

        static QuadraticCase With(double[] costs, double lower) => new(
            [[0.08, 0, 0], [0, 0, 0], [0, 0, 0]], costs, [new Row([1, 1, 1], 1000, 1000)],
            [0, lower, lower], [1500, 1500, 1500]);
    }

    [Theory]
    [MemberData(nameof(HardPortfolios))]
    public void Minimize_ForPortfoliosThatWereRefused_PutsAllInCash(string covariance, double[] returns, double money)
    {
        // the covariance is in units of 2^-13, row by row, without the last asset, which is cash
        double[][] risky = [.. covariance.Split(';').Select(row => row.Split(' ').Select(double.Parse).ToArray())];
        var n = returns.Length;
        foreach (var variance in new[] { 0, 1e-34, 1e-26, 1e-20 })
        {
            var program = new QuadraticCase(
                [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
                    i < n - 1 && j < n - 1 ? risky[i][j] / 8192 : i == j ? variance : 0).ToArray())],
                new double[n],
                [new Row([.. returns.Select(_ => 1.0)], money, money), new Row(returns, returns[^1] * money, Infinity)],
                new double[n], [.. returns.Select(_ => money)]);

            var shares = QuadraticAssert.Solves(program).Position;

            Assert.InRange(shares.AsSpan()[..^1].ToArray().Sum(), 0, 2e-15 * money);
        }
    }

    // the search went round and round over shares of 1e-20 of the money
    public static TheoryData<string, double[], double> HardPortfolios => new()
    {
        { "49 -24 -64;-24 273 96;-64 96 289", [-0.01, 0.08, 0.01, 0.07], 1e6 },
        { "153 40 200 48;40 401 0 96;200 0 433 88;48 96 88 129", [0.02, 0.12, 0.04, 0, 0.05], 1e6 },
        { "281 160 96 -80;160 289 264 -96;96 264 345 8;-80 -96 8 153", [0.1, -0.02, 0, 0.04, 0.08], 1000 },
        { "193 -128 32 -48;-128 233 -80 64;32 -80 225 -64;-48 64 -64 49", [0.02, 0.01, 0.08, 0, 0.06], 1000 },
        { "465 -192 48 -376;-192 401 -16 136;48 -16 321 -160;-376 136 -160 369", [0.04, 0, 0.11, 0.12, 0.11], 1 },
        { "289 136 160 -24;136 329 64 -112;160 64 241 -88;-24 -112 -88 305", [0.03, 0.11, 0.03, -0.01, 0.08], 1 },
        { "169 -88 80;-88 225 -8;80 -8 201", [-0.02, 0.11, 0.1, 0.09], 1 },
        { "265 -48 56 80;-48 241 112 0;56 112 161 56;80 0 56 241", [0.12, 0.11, 0.11, 0, -0.01], 1e6 },
        { "281 -72 -128 -136;-72 305 -48 184;-128 -48 265 64;-136 184 64 233", [0.06, 0.12, 0.02, 0.04, 0.09], 1000 },
        { "217 -208 8 -136;-208 353 -120 248;8 -120 161 -128;-136 248 -128 217", [-0.01, 0.08, 0.04, 0.01, 0.06], 1e6 },
    };

    // two shares, a bond, and cash
    private static double[][] WithCash(double variance) =>
    [
        [0.0343017578125, 0.01953125, 0.001953125, 0], [0.01953125, 0.0352783203125, 0.00390625, 0],
        [0.001953125, 0.00390625, 0.0059814453125, 0], [0, 0, 0, variance],
    ];
}
