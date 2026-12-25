using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Programs whose numbers say the same thing twice, or nearly 0, but for a last digit. The digit may not decide:
/// each has the answer of the program without it.
/// </summary>
public class QuadraticLastDigitTests
{
    private const double Infinity = double.PositiveInfinity;

    [Theory]
    [InlineData(1)]
    [InlineData(1e6)]
    [InlineData(1e-6)]
    public void Minimize_WhenALimitIsWhatRoundingLeftOfZero_IsNotStoppedByIt(double size)
    {
        // (x - 1)^2 + (y - 2)^2 with x - y = 0.3 - 0.2 - 0.1, which is -3e-17 in doubles. So both are 3/2
        var nearlyZero = 0.3 - 0.2 - 0.1;
        Assert.NotEqual(0, nearlyZero);

        foreach (var constraint in new[] { Exactly([1, -1], nearlyZero), AtLeast([1, -1], nearlyZero) })
        {
            var program = Program(
                [[2, 0], [0, 2]], [-2 * size, -4 * size], [constraint], [-Infinity, -Infinity], [Infinity, Infinity]);
            var answer = QuadraticAssert.Solves(program);

            Assert.Equal([1.5 * size, 1.5 * size], answer.Position.ToArray(), Within(1e-16 + 1e-15 * size));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Minimize_WhenManyLimitsAreNearlyZero_PassesTheLengthOnInAnyOrder(bool isReversed)
    {
        // (a - 2)^2 with a = b, b = c, and so on. Only the first says how long the others are
        const int Inputs = 6;
        var equalities = Enumerable.Range(0, Inputs - 1).Select(i => Exactly(
            [.. Enumerable.Range(0, Inputs).Select(j => j == i ? 1.0 : j == i + 1 ? -1 : 0)], 0.3 - 0.2 - 0.1));
        double[][] hessian = [.. Enumerable.Range(0, Inputs).Select(i =>
            Enumerable.Range(0, Inputs).Select(j => i == 0 && j == 0 ? 2.0 : 0).ToArray())];
        var program = Program(
            hessian, [-4, .. new double[Inputs - 1]], [.. isReversed ? equalities.Reverse() : equalities],
            new double[Inputs], [.. Enumerable.Repeat(Infinity, Inputs)]);

        // OptimalityJudge measures an input by its own constraints alone, and those say 3e-17 here
        var answer = program.Minimize();

        Assert.All(answer.Position.ToArray(), at => Assert.Equal(2, at, 1e-15));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e6)]
    [InlineData(1e-6)]
    public void Minimize_WhenOneConflictIsInTwoUnits_NamesThoseTwo(double unit)
    {
        // -0.003x + y + 7z is at least 5 in feet, and at most 4 in minutes. A last digit of the factors is left when
        // they are added up, and the third constraint, which could mend that digit, has no part in the conflict
        var program = Program(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [0, 0, 2.1],
            [
                AtLeast([-0.0009144000000000001 * unit, 0.3048 * unit, 2.1336000000000004 * unit], 1.524 * unit),
                AtMost([-0.18, 60, 420], 240),
                Between([-0.0002857142857142857, 0, -4], -2.4285714285714284, -1),
            ],
            [0, 0, 0], [8000, 9, Infinity]);

        Assert.Contains("constraints[0], [1]", QuadraticAssert.IsImpossible(program));
    }

    [Fact]
    public void Minimize_WhenNoInputFeelsAPriceButByItsLastDigit_LeavesItOut()
    {
        // the dual of a program with the value -0.298. The first two costs ask for prices of -0.2 and 3e-18, and an
        // input without a cost would only feel the second
        double[] free = [-Infinity, -Infinity, 0, 0, -Infinity, -Infinity, 0, -Infinity, 0, -Infinity];
        double[] upper = [Infinity, Infinity, Infinity, Infinity, Infinity, 0, Infinity, 0, Infinity, 0];
        var hessian = Enumerable.Range(0, 10).Select(_ => new double[10]).ToArray();
        (hessian[0][0], hessian[0][1], hessian[1][0], hessian[1][1]) = (0.1, 0.2, 0.2, 0.4);
        var program = Program(
            hessian, [0, 0, -0.06, 0.04, 0, -0.06, 0.4, 0, 3, 0],
            [
                Exactly([0.1, 0.2, 0.3, -0.2, 0, 0.3, -1, -1, 0, 0], -1.5),
                Exactly([0.2, 0.4, -0.1, -0.2, 0.2, 0.2, 0, 0, -1, -1], -2.4),
            ],
            free, upper);

        var answer = QuadraticAssert.Solves(program);

        Assert.Equal(0.298, answer.Value, 1e-15);
        Assert.Equal(0, answer.ShadowPrices[1]);
    }

    [Fact]
    public void Minimize_WhenAnAnswerIsProved_DoesNotLookForAWayDownInTheLastDigits()
    {
        // (3a + 3b - 2c)^2 / 20 is flat along a - b and 2a + 3c, and 0.4 * 0.9 - 0.6 * 0.6 is 6e-17 in doubles
        var hessian = Enumerable.Range(0, 9).Select(_ => new double[9]).ToArray();
        double[] a = [0.9, 0.9, -0.6], c = [-0.6, -0.6, 0.4];
        foreach (var (row, factors) in new[] { a, a, c }.Index()) factors.CopyTo(hessian[row], 0);
        double[] free = [-Infinity, -Infinity, -Infinity, 0, -Infinity, 0, -Infinity, 0, -Infinity];
        double[] upper = [Infinity, Infinity, Infinity, Infinity, 0, Infinity, 0, Infinity, 0];
        var program = Program(
            hessian, [0, 0, 0, 0, -3, 0.7, -0.9, 3.6, 0.6],
            [
                Exactly([.. a, -1, -1, 0, 0, 0, 0], -1.9), Exactly([.. a, 0, 0, -1, -1, 0, 0], -1.8),
                Exactly([.. c, 0, 0, 0, 0, -1, -1], 1.3),
            ],
            free, upper);

        Assert.Equal(0.4395, QuadraticAssert.Solves(program).Value, 1e-14);
    }

    [Fact]
    public void Minimize_WhenEqualitiesAreRepeatedInOtherUnits_DoesNotLetTheirLastDigitChooseThePlace()
    {
        // the third and fourth are the second in other units. Taken to the last digit, the four settle one position,
        // with the value 26 and prices of 3e17. The first two leave a line open, and on that -477.11125 is lowest
        var far = QuadraticAssert.Solves(Program(
            [[0, 0, 0], [0, 1, 0], [0, 0, 0]], [-0.4, -0.3, 0.9],
            [
                Exactly([2, 1.7, -1.8], 12.16), Exactly([-1.7, -0.1, 1.5], -0.3),
                Exactly([-0.17, -0.010000000000000002, 0.15000000000000002], -0.03),
                Exactly([-0.017, -0.001, 0.015], -0.003),
            ],
            [-Infinity, -Infinity, -Infinity], [Infinity, Infinity, Infinity]));
        Assert.Equal(-477.11125, far.Value, 1e-10);
        Assert.InRange(far.ShadowPrices.ToArray().Max(Math.Abs), 0, 1e5);

        // the same with two pairs: 11.82, and not 22.27
        var near = QuadraticAssert.Solves(Program(
            [[0, 0, 0], [0, 0, 0], [0, 0, 2]], [0.5, -0.7, -0.7],
            [
                Exactly([-1.2, 1.3, -1.2], -8.56), Exactly([4.5, -4.800000000000001, -2.7], -3.66),
                Exactly([-0.08, 0.08666666666666667, -0.08], -0.5706666666666667), Exactly([1.5, -1.6, -0.9], -1.22),
            ],
            [0, 0, 0], [Infinity, Infinity, Infinity]));
        Assert.Equal(11.82, near.Value, 1e-11);
    }

    private static QuadraticCase Program(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper) => new(
            hessian, costs, [.. constraints.Select(c => new Row([.. c.Factors], c.Lower, c.Upper))], lower, upper);

    private static Func<double, double, bool> Within(double room) => (a, b) => Math.Abs(a - b) <= room;
}
