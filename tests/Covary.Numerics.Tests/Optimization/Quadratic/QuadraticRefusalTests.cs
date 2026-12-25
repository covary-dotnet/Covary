using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using QuickCheck;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Programs with a plain answer, which must not be refused because rounding came near them.
/// </summary>
public class QuadraticRefusalTests
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WhenOneEqualityFollowsFromTheOthers_IsNotStoppedByItsLastDigit()
    {
        // water flows round a ring of three pipes. 2.2 comes in, and 1.9 and 0.3 go out. In doubles 2.2 - 1.9 - 0.3 is
        // 3e-16, so in fractions the last equality is not quite what the others give
        var ring = new QuadraticCase(
            [[0, 0, 0], [0, 0, 0], [0, 0, 0.3]], [0, 0, 0],
            [new Row([0, 0, 1], 0, 0), new Row([1, 0, 0], 2.2, 2.2), new Row([-1, 1, 0], -1.9, -1.9),
                new Row([0, -1, 1], -0.3, -0.3)],
            [0, 0, 0], [Infinity, Infinity, Infinity]);

        var flows = QuadraticAssert.Solves(ring).Position;
        Assert.Equal(2.2, flows[0], 1e-15);
        Assert.Equal(0.3, flows[1], 1e-15);
        Assert.Equal(0, flows[2], 1e-15);

        // with another square, and shares that have to be 0.1, 0.2 and 0.3, which add up to 0.6000000000000001
        foreach (var bend in new[] { 0, 1, 1e-9 })
            QuadraticAssert.Solves(ring with { Hessian = [[bend, 0, 0], [0, bend, 0], [0, 0, 0.3]] });
        QuadraticAssert.Solves(new(
            Diagonal(1, 1, 1), [0, 0, 0], [new Row([1, 1, 1], 0.6, 0.6)], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]));
        QuadraticAssert.Solves(new(
            Diagonal(1, 1, 1), [0, 0, 0], [new Row([1, 1, 1], 0.6000000000000001, Infinity)],
            [0, 0, 0], [0.1, 0.2, 0.3]));
    }

    [Fact]
    public void Minimize_WhenUnitsAreMixed_IsNotStoppedByTheirRounding()
    {
        // inputs in feet, hours, inches and cents. The first two have no squares
        QuadraticAssert.Solves(new(
            Diagonal(0, 0, 0), [0, 0, 0],
            [new Row([1, 0, 0], 0, 0), new Row([0, 1 / 60.0, 1], 600, 600), new Row([1, 0.0254 / 36, 0], 12.7, 12.7),
                new Row([0, 0, 1 / 6000.0], 0.05, 0.05)],
            [0, 0, 0], [Infinity, Infinity, Infinity]));
        QuadraticAssert.Solves(new(
            Diagonal(0, 0), [0, 0], [new Row([1 / 2.54, 0.01], 1000000, 1000000), new Row([0, -0.7], 0, Infinity)],
            [0, -50000000], [2540000, Infinity]));

        var mixed = new QuadraticCase(
            Diagonal(1e-29, 0, 4e-8, 4e-12), [1e-9, 0, 0, 0],
            [new Row([0.01, 10000, 0.01, 0.0001], 700, 700), new Row([0.0091, 9100, 0.012, 0.00012], 690, Infinity)],
            [0, 0, 0, 0], [Infinity, 0.1, Infinity, Infinity]);
        QuadraticAssert.Solves(mixed, ExactAnswer.Of(mixed), compare: false);
    }

    [Fact]
    public void Minimize_WhenTwoAssetsPayAlmostTheSame_TakesTheOneThatPaysEnough()
    {
        // for each 1 of the money the third pays 3.3528e-5 / 1000, which is just enough, and the second 0.11 / 3280840,
        // which is less by 3e-8 of it. So nearly all goes into the third, although only that one has a risk
        var program = new QuadraticCase(
            Diagonal(3e-25, 0, 1), [0, 0, 0],
            [new Row([1, 3280840, 1000], 1e12, 1e12), new Row([0, 0.11, 3.3528e-5], 33528, Infinity)],
            [0, 0, 0], [Infinity, Infinity, Infinity]);
        QuadraticAssert.Solves(program, ExactAnswer.Of(program), compare: false);
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Minimize_WhenConstraintsAgreeToTenDigits_FindsAnAnswer(double size)
    {
        // the closest point to (2, 2) with x + y <= 2 and (1 + d) * x + y <= 2 + d / 2, which meet at (1/2, 3/2)
        foreach (var d in new[] { 1e-3, 1e-6, 1e-9, 1e-10 })
        {
            var program = new QuadraticCase(
                Diagonal(1, 1), [-2 * size, -2 * size],
                [new Row([1, 1], -Infinity, 2 * size), new Row([1 + d, 1], -Infinity, (2 + d / 2) * size)],
                [0, 0], [9 * size, 9 * size]);
            QuadraticAssert.Solves(program, ExactAnswer.Of(program), compare: false);
        }
    }

    [Fact]
    public void Minimize_WhenConstraintsAreRepeated_GivesTheAnswerOfOne()
    {
        // the closest point to (3, 2, 1) with x + 2y + 3z = 6 is off it by 4 / 14 times (1, 2, 3)
        Row row = new([1, 2, 3], 6, 6);
        var program = new QuadraticCase(Diagonal(2, 2, 2), [-6, -4, -2], [row], [0, 0, 0], [9, 9, 9]);
        var expected = ExactAnswer.Of(program);

        foreach (var times in new[] { 1, 2, -1, 0.5, 1024 })
            foreach (var copies in new[] { 1, 3 })
            {
                var again = new Row([.. row.Factors.Select(factor => factor * times)], 6 * times, 6 * times);
                var repeated = program with { Rows = [row, .. Enumerable.Repeat(again, copies)] };
                Assert.Equal(expected.Position, QuadraticAssert.Solves(repeated).Position.ToArray(), IsClose);
                Assert.Equal(expected.Position, QuadraticAssert.Solves(
                    repeated with { Rows = [.. repeated.Rows.Reverse()] }).Position.ToArray(), IsClose);
            }

        // a third of the constraint and 0.7 times it are only the same but for the last digit
        foreach (var times in new[] { 1 / 3.0, 0.7 })
            QuadraticAssert.Solves(program with
            {
                Rows = [row, new Row([.. row.Factors.Select(factor => factor * times)], -Infinity, 6 * times)],
            });
    }

    [Fact]
    public void ShadowPrices_WhenOneConstraintIsNearlyAnother_AreNoLargerThanTheyNeedToBe()
    {
        // x - y = 0 and x + y = 2 settle (1, 1). The derivatives are 2 and 0 there, which is 1 of each. The last
        // constraint is nearly the second, and those two alone would need prices of 2 / d and -2 / d
        foreach (var d in new[] { 1e-3, 1e-6, 1e-9 })
        {
            Row across = new([1, -1], 0, 0), along = new([1, 1], 2, 2), almost = new([1, 1 + d], 2 + d, 2 + d);
            Row[][] orders = [[across, along, almost], [along, almost, across], [almost, across, along]];
            foreach (var rows in orders)
            {
                var answer = QuadraticAssert.Solves(new(
                    Diagonal(1, 1), [1, -1], rows, [-Infinity, -Infinity], [Infinity, Infinity]));
                Assert.All(answer.ShadowPrices.ToArray(), price => Assert.InRange(price, -3, 3));
            }
        }
    }

    [Fact]
    public void Minimize_WhenInputsAreHeld_SolvesForTheRest()
    {
        // x and z are given. y is lowest at 3 - x - z
        var program = new QuadraticCase(
            [[2, 1, 0], [1, 1, 1], [0, 1, 4]], [5, -3, -7], [new Row([1, 1, 1], -Infinity, 9)],
            [1.5, 0, 0.25], [1.5, 9, 0.25]);
        Assert.Equal([1.5, 1.25, 0.25], QuadraticAssert.Solves(program).Position.ToArray());

        // all of them held, with a constraint that they just meet
        double[] at = [1.5, 1.25, 0.25];
        var held = program with { Rows = [new Row([1, 1, 1], 3, 3)], Lower = at, Upper = at };
        Assert.Equal(at, QuadraticAssert.Solves(held).Position.ToArray());
    }

    [Fact]
    public void Minimize_WhenTheHessianIsZero_AgreesWithLinearProgram()
    {
        // LinearProgram is not the judge here, as the conditions of the lowest point are. It has to say the same
        foreach (var chosen in ChosenProgram.With(Twist.ManyMet | Twist.Repeated, 4).Sample(60, 3))
        {
            // H = 0 with the derivatives H * x + c of the chosen point as the costs, so it stays the lowest
            var (program, x) = (chosen.Program, Vector<double>.From(chosen.Position));
            var derivatives = Matrix<double>.From(program.Hessian) * x + Vector<double>.From(program.Costs);
            program = program with
            {
                Hessian = [.. program.Hessian.Select(row => new double[row.Length])],
                Costs = derivatives.ToArray(),
            };

            var answer = QuadraticAssert.Solves(program);

            var linear = LinearProgram.Minimize(
                program.Costs, [.. program.Rows.Select(row => Between(row.Factors, row.Lower, row.Upper))],
                program.Lower, program.Upper);
            Assert.Equal(derivatives.Dot(x), answer.Value, 1e-11);
            Assert.Equal(linear.Value, answer.Value, 1e-11);
        }

        QuadraticCase none = new(Diagonal(0, 0), [-1, 1], [new Row([1, -1], 1, 2)], [0, 0], [Infinity, Infinity]);
        QuadraticAssert.Solves(none);
        QuadraticAssert.IsEndless(none with { Costs = [-1, 0.5] });
        QuadraticAssert.IsImpossible(none with { Rows = [.. none.Rows, new Row([1, -1], -Infinity, 0.5)] });
    }

    [Theory]
    [InlineData(Twist.Repeated)]
    [InlineData(Twist.NearlyEqual)]
    [InlineData(Twist.HugePrices)]
    [InlineData(Twist.LargeConstant)]
    [InlineData(Twist.Cancel)]
    [InlineData(Twist.Halves)]
    [InlineData(Twist.Units)]
    [InlineData(Twist.ManyMet)]
    [InlineData(Twist.HeldAndFree)]
    internal void Minimize_ForProgramsThatAreHardInOneWay_AnswersEachOfThem(Twist twist)
    {
        // each is made from its answer, so it has one, and it is known
        foreach (var chosen in ChosenProgram.With(twist).Sample(60, 1)) QuadraticAssert.FindsWhatWasChosen(chosen);
    }

    private static double[][] Diagonal(params double[] bends) =>
        [.. bends.Select((bend, i) => bends.Select((_, j) => i == j ? bend : 0).ToArray())];

    private static bool IsClose(double a, double b) => Math.Abs(a - b) <= 1e-13;
}
