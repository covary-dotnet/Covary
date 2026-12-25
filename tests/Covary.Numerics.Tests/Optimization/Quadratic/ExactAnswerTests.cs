using Covary.Numerics.Arithmetic;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>The exact judge of small programs, against answers that were worked out by hand.</summary>
public class ExactAnswerTests
{
    private const double Infinity = double.PositiveInfinity;

    [Theory]
    [InlineData(0)]
    [InlineData(5e-324)] // the smallest double
    [InlineData(-1.5)]
    [InlineData(0.1)]
    [InlineData(-6.02214076e23)]
    [InlineData(double.MaxValue)]
    public void Exact_ForAnyDouble_HoldsItAndGivesItBack(double value)
    {
        Assert.Equal(value, ((Exact)value).ToDouble());
        Assert.Equal((Fraction)value + (Fraction)0.7, ToFraction((Exact)value + 0.7));
        Assert.Equal((Fraction)value * (Fraction)0.7, ToFraction((Exact)value * 0.7));
        Assert.Equal(value.CompareTo(0.1), ((Exact)value).CompareTo(0.1));

        static Fraction ToFraction(Exact exact) => new Fraction(exact.Whole, 1) * (exact.Power < 0
            ? new Fraction(1, System.Numerics.BigInteger.One << -exact.Power)
            : new Fraction(System.Numerics.BigInteger.One << exact.Power, 1));
    }

    [Fact]
    public void Of_ForAPortfolio_GivesItsFractions()
    {
        // four shares with a return of at least 7%. Their covariance is given in units of 0.0001
        var answer = ExactAnswer.Of(new(
            [[800, 120, 40, 0], [120, 450, 80, 20], [40, 80, 200, 10], [0, 20, 10, 50]], [0, 0, 0, 0],
            [new Row([1, 1, 1, 1], 1, 1), new Row([12, 8, 6, 3], 7, Infinity)],
            [0, 0, 0, 0], [Infinity, Infinity, Infinity, Infinity]));

        Assert.Equal(Verdict.Lowest, answer.Verdict);
        Assert.Equal(
            [1893 / 7732.0, 4232 / 25129.0, 31981 / 100516.0, 13499 / 50258.0], answer.Position, IsLastDigit);
        Assert.Equal(5668475 / 100516.0, answer.Value, 1e-13);
        Assert.Equal(1166085 / 50258.0, answer.Prices[1], 1e-14);
        Assert.True(answer.HasOnePosition && answer.HasOnePriceEach);
    }

    [Fact]
    public void Of_WhenThereIsNoLowestPoint_SaysWhy()
    {
        QuadraticCase flat = new([[1, -1], [-1, 1]], [0, 0], [], [-Infinity, -Infinity], [Infinity, Infinity]);
        Row atLeast3 = new([1, 1], 3, Infinity), atMost2 = new([1, 1], -Infinity, 2);

        // (x - y)^2 / 2 is 0 wherever x = y. With a cost along that line it falls without end
        Assert.Equal(Verdict.Lowest, ExactAnswer.Of(flat).Verdict);
        Assert.Equal(Verdict.Endless, ExactAnswer.Of(flat with { Costs = [1, 0] }).Verdict);
        Assert.Equal(Verdict.Endless, ExactAnswer.Of(flat with { Costs = [1e-300, 0] }).Verdict);

        // x + y is 3 at least, and 2 at most. That comes first, also if the value would fall without end
        Assert.Equal(Verdict.Impossible, ExactAnswer.Of(flat with { Rows = [atLeast3, atMost2] }).Verdict);
        Assert.Equal(
            Verdict.Impossible, ExactAnswer.Of(flat with { Costs = [1, 0], Rows = [atLeast3, atMost2] }).Verdict);
        Assert.False(ExactAnswer.IsPossible(flat with { Rows = [atLeast3], Upper = [1, 1] }));

        // 1.5 + 1.5 is exactly 3, and the last digit less is not
        Assert.True(ExactAnswer.IsPossible(flat with { Rows = [atLeast3], Upper = [1.5, 1.5] }));
        Assert.False(ExactAnswer.IsPossible(
            flat with { Rows = [atLeast3], Upper = [1.5, Math.BitDecrement(1.5)] }));
    }

    [Fact]
    public void Of_WhenOtherAnswersAreAsGood_SaysSo()
    {
        // (x + y - 1)^2 / 2 is 0 along a whole line
        QuadraticCase line = new([[1, 1], [1, 1]], [-1, -1], [], [0, 0], [9, 9]);
        Assert.False(ExactAnswer.Of(line).HasOnePosition);
        Assert.True(ExactAnswer.Of(line with { Hessian = [[2, 1], [1, 2]] }).HasOnePosition);

        // a constraint that is given twice can share its price in any way
        Row row = new([1, 1], -Infinity, 0.5);
        Assert.True(ExactAnswer.Of(line with { Rows = [row] }).HasOnePriceEach);
        Assert.False(ExactAnswer.Of(line with { Rows = [row, row] }).HasOnePriceEach);
    }

    [Fact]
    public void Of_ForProgramsThatWereMadeFromTheirAnswer_FindsThatAnswer()
    {
        // two ways to a right answer that share nothing: this one is chosen, and the search has to find it
        var (compared, prices, exact) = (0, 0, 0);
        var programs = Enum.GetValues<Twist>().SelectMany(twist => ChosenProgram.With(twist, 3).Sample(12, 1))
            .Concat(ChosenProgram.Mixed(3).Sample(40, 1)).ToArray();
        foreach (var chosen in programs)
        {
            if (!chosen.IsExact()) continue;
            exact++;
            if (chosen.Prices.Length > 6) continue;

            var answer = ExactAnswer.Of(chosen.Program);
            Assert.Equal(Verdict.Lowest, answer.Verdict);
            var value = OptimalityJudge.ValueAt(chosen.Program, chosen.Position).ToDouble();
            Assert.Equal(value, answer.Value, IsLastDigit);
            Assert.Null(OptimalityJudge.FaultOf(
                chosen.Program, chosen.Position, answer.Value, chosen.Prices));
            if (answer.HasOnePosition)
            {
                Assert.Equal(chosen.Position, answer.Position, IsLastDigit);
                compared++;
            }

            if (answer.HasOnePosition && answer.HasOnePriceEach)
            {
                Assert.Equal(chosen.Prices, answer.Prices, IsLastDigit);
                prices++;
            }
        }

        // nearly all of them have no rounding at all, and about half have only one answer
        Assert.InRange(exact, 0.9 * programs.Length, programs.Length);
        Assert.InRange(compared, 60, programs.Length);
        Assert.InRange(prices, 40, programs.Length);
    }

    private static bool IsLastDigit(double a, double b) => Math.Abs(a - b) <= 4e-16 * Math.Abs(a);
}
