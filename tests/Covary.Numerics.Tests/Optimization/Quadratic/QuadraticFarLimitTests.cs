using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Many people write 1e30 for no limit. It may not change the answer, or make room for a wrong one.
/// </summary>
public class QuadraticFarLimitTests
{
    private const double Infinity = double.PositiveInfinity;

    public static TheoryData<double> Sizes => [1e10, 1e15, 1e20, 1e25, 1e28, 1e29, 1e30, 1e100, 1e300, double.MaxValue];

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Minimize_WithAFarLimit_GivesTheAnswerWithoutIt(double far)
    {
        // the least x^2 + y^2 - 2x - 6y with x + y at most 3 is at (1/2, 5/2)
        var program = new QuadraticCase(
            [[2, 0], [0, 2]], [-2, -6], [new([1, 1], -Infinity, 3)], [0, 0], [Infinity, Infinity]);
        double[] both = [far, far];
        QuadraticCase[] others =
        [
            program with { Upper = both },
            program with { Upper = [far, Infinity] },
            program with { Upper = [far, 7] },
            program with { Lower = [-far, -far] },
            program with { Lower = [-far, 0], Upper = both },
            program with { Rows = [new([1, 1], -far, 3)] },
            program with { Rows = [new([1, 1], -far, 3), new([1, -1], -far, far)], Upper = both },
            program with { Rows = [new([1, 1], -Infinity, 3), new([1, 0], -far, far)], Lower = [-far, -far] },
        ];

        Assert.All(others, other =>
        {
            var answer = QuadraticAssert.Solves(other, judge: WithoutFar(other));
            Assert.Equal([0.5, 2.5], answer.Position.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-15);
            Assert.Equal(-9.5, answer.Value, 1e-14);
        });
    }

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Minimize_WhenTheValueIsFlatAlongAWay_DoesNotFollowItToAFarLimit(double far)
    {
        // three squares that are nothing along one way. At -6e29 their terms would be so large that any slope is only
        // their rounding
        var program = new QuadraticCase(
            [[18, 9, 6], [9, 5, 1], [6, 1, 10]], [192, 95, 72], [],
            [-Infinity, -4, -Infinity], [Infinity, Infinity, Infinity]);

        QuadraticAssert.SolvesWithMore(program, program with { Lower = [-far, -4, -far], Upper = [far, far, far] });
    }

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Minimize_WhenAFarLimitIsAllThereIs_StillGivesZero(double far)
    {
        var square = new QuadraticCase([[1]], [0], [], [-far], [Infinity]);

        Assert.Equal(0, QuadraticAssert.Solves(square, judge: square with { Lower = [-Infinity] }).Value);
    }

    [Theory]
    [InlineData(1e10)]
    [InlineData(1e30)]
    [InlineData(1e100)]
    public void Minimize_WhenAFarLimitIsWhatStopsTheValue_EndsThere(double far)
    {
        // the least -x + (y - 1)^2 with x at most 1e30, and y at most as much more
        var answer = QuadraticProgram.Minimize(
            Matrix<double>.From([[0, 0], [0, 2]]), [-1, -2], [], [0, 0], [far, 1e6 * far]);

        Assert.Equal([far, 1], answer.Position.ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public void Minimize_WhenALargeLimitIsJustMet_GivesItAPrice(int sign)
    {
        // two constraints that are nearly the same cross at x = 1310720, and that is also the limit of x. Without it
        // their prices are -1497967 and 748983, and with it one of them does with 1/4
        double[] Limits(double x, double y) => sign > 0 ? [x, y] : [-x, -y];
        var zeros = Limits(0, 0);
        var most = Limits(1310720, 16777216);
        var program = new QuadraticCase(
            [[0, 0], [0, 0]], Limits(-0.5625, -0.3125004768371582),
            [new(Limits(0.875, -0.625), -Infinity, 0), new(Limits(1.75, -1.2500009536743164), -1.75, Infinity)],
            sign > 0 ? zeros : most, sign > 0 ? most : zeros);

        var answer = QuadraticAssert.Solves(program);

        Assert.Equal(-1310720.875, answer.Value);
        Assert.All(answer.ShadowPrices.ToArray(), price => Assert.InRange(price, -1, 1));
    }

    [Theory]
    [InlineData(1e10)]
    [InlineData(1e30)]
    [InlineData(1e300)]
    public void Minimize_WhenLimitsConflictBesideAFarOne_NamesThose(double far)
    {
        // -3x + 2y is at most -8, and a third of -9x + 6y is at least -7
        var program = new QuadraticCase(
            [[0, 0], [0, 0]], [0, -4], [new([-9, 6], -21, far), new([-3, 2], -far, -8)], [-far, -far], [far, far]);

        Assert.Contains("constraints[0], [1]", QuadraticAssert.IsImpossible(program));
    }

    // the terms of a limit that plays no part would allow anything
    private static QuadraticCase WithoutFar(QuadraticCase program)
    {
        double Take(double limit) => Math.Abs(limit) >= 1e10 ? limit * Infinity : limit;

        return program with
        {
            Rows = [.. program.Rows.Select(row => row with { Lower = Take(row.Lower), Upper = Take(row.Upper) })],
            Lower = [.. program.Lower.Select(Take)],
            Upper = [.. program.Upper.Select(Take)],
        };
    }
}
