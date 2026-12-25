using Covary.Numerics.LinearAlgebra;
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
    public void Minimize_WhenOneEqualityIsGivenTwice_StillFallsAlongIt()
    {
        // 2x + 1.3y = 5.96, and the same in hundredths. In fractions the two cross at (4.03, -1.62), but only as 0.013
        // is 0.013000000000000001. Along the line -0.1x - 0.9y falls without end
        var program = Program(
            [[0, 0], [0, 0]], [-0.1, -0.9],
            [Exactly([0.02, 0.013000000000000001], 0.0596), Exactly([2, 1.3], 5.96)],
            [-Infinity, -Infinity], [Infinity, Infinity]);

        QuadraticAssert.IsEndless(program);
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

    [Fact]
    public void Minimize_WhenOnlyDifferencesOfInputsMatter_DoesNotSendAllOfThemFarAway()
    {
        // three stations in a grid, where the flows follow from the differences of the angles. Any amount can be added
        // to all angles, and with 1e16 their differences would be lost
        var program = Program(
            Diagonal(180000000, 0.0006944444444444445, 0, 0, 0, 0), [5600000000, 6944.444444444444, 0, 0, 0, 0],
            [
                Exactly([0, 0, -22500, 22.5, 3.6, 0], 0),
                Exactly([0, 0, 588.235294117647, -0.588235294117647, 0, 100], 0),
                Exactly([100, 0, 0, 0, -0.001, 1], 60), Exactly([0, 1, 0, 0, 3.6, -3600], 255600),
            ],
            [0, 0, -Infinity, -Infinity, -Infinity, -Infinity],
            [10, 3600000, Infinity, Infinity, Infinity, Infinity]);

        var answer = QuadraticAssert.Solves(program);

        Assert.Equal(3352224500, answer.Value, 1e-3);
        Assert.InRange(answer.Position.ToArray().Max(Math.Abs), 0, 1e7);
    }

    [Fact]
    public void Minimize_WhenManySlopesComeToZeroAtOnce_StillEndsOnAnAnswer()
    {
        // five squares of three ways, in mixed units, so that many positions are as low
        var program = Program(
            [
                [127937028888.88889, 15352443466666.666, -4637494833333.333, -83665960000000, -5472369466.666667],
                [15352443466666.666, 1842293216000000, -556499380000000, -10039915200000000, -656684336000],
                [-4637494833333.333, -556499380000000, 747367020000000, -21450566600000000, -319186908000],
                [-83665960000000, -10039915200000000, -21450566600000000, 6.66969102E+18, 54252378400000],
                [-5472369466.666667, -656684336000, -319186908000, 54252378400000, 1077865112],
            ],
            [-2151497300000, -258179676000000, 330718824000000, -37538472400000000, -148645530000], [],
            [0, 0, 0, 0, 0], [300, 5, 5, 0.05, 5000]);

        Assert.Equal(-132735822643306.22, QuadraticAssert.Solves(program).Value, 1);

        var another = Program(
            [
                [21.27196292392585, 108061.57165354332, -207.25787401574783, 54.48328897637796],
                [108061.57165354333, 548952784.0000001, -1052869.999999999, 276775.10800000007],
                [-207.25787401574783, -1052869.999999999, 3089968.6800000006, 548.3600000000024],
                [54.48328897637796, 276775.10800000007, 548.3600000000024, 271.45342800000003],
            ],
            [-12.02315984251968, -61077.65199999998, 18238.4936, 4.313576000000012], [],
            [0, 0, 0, 0], [2.54, 0.001, 0.01, 1]);

        Assert.Equal(-3.397814604974388, QuadraticAssert.Solves(another).Value, 1e-14);
    }

    [Fact]
    public void Position_WhenALimitIsMinusZero_IsZero()
    {
        var answer = QuadraticProgram.Minimize(Matrix<double>.From([[1]]), [1], [], [-0.0], [-0.0]);

        Assert.False(double.IsNegative(answer.Position[0]));
    }

    private static double[][] Diagonal(params double[] bends) => [.. bends.Select((bend, i) =>
        Enumerable.Range(0, bends.Length).Select(j => i == j ? bend : 0).ToArray())];

    private static QuadraticCase Program(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper) => new(
            hessian, costs, [.. constraints.Select(c => new Row([.. c.Factors], c.Lower, c.Upper))], lower, upper);

    private static Func<double, double, bool> Within(double room) => (a, b) => Math.Abs(a - b) <= room;
}
