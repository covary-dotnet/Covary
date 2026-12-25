using Covary.Tests;
using QuickCheck;
using QuickCheck.Choices;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// What a caller can add to a program without changing what it asks: 1e30 where there is no limit, a constraint that is
/// always kept, an input that is nowhere. None of it may change the answer, or make room for a wrong one.
/// </summary>
public class QuadraticFarLimitRules
{
    private const double Infinity = double.PositiveInfinity;

    [Fact]
    public void Minimize_WithWhatMayNotMatter_GivesTheSameAnswer() =>
        Property.ForAll(Generate.From(source =>
        {
            var family = source.Draw(Generate.Elements(
                RealProgram.Portfolio, RealProgram.CashThatJustPays, RealProgram.Flows, RealProgram.Mixture,
                RealProgram.Separation, RealProgram.Control, RealProgram.InAnyUnits));
            var program = source.Draw(family);

            return (Program: program, More: WithMore(program, source));
        }), drawn => QuadraticAssert.SolvesWithMore(drawn.Program, drawn.More)).CheckOn(300);

    [Fact]
    public void Minimize_WithWhatMayNotMatter_IsStillImpossible() =>
        Property.ForAll(SmallQuadratic.Any.SelectMany(program => Generate.From(source =>
            (Program: program, More: WithMore(program, source)))), drawn =>
        {
            Property.Assume(!ExactAnswer.IsPossible(drawn.Program));

            QuadraticAssert.IsImpossible(drawn.More);
        }).CheckOn(30);

    /// <summary>Puts far limits where there are none, and adds constraints and an input that change nothing.</summary>
    private static QuadraticCase WithMore(QuadraticCase program, ChoiceSource source)
    {
        double Far(double limit) => !double.IsInfinity(limit) || Whole(0, 3) == 0 ? limit
            : Math.CopySign(source.Draw(Generate.Elements(1e18, 1e20, 1e25, 1e30, 1e30, 1e100, 1e300)), limit);
        int Whole(int least, int most) => source.Draw(Generate.Between(least, most));

        var n = program.Inputs;
        var rows = program.Rows.Select(row => row with { Lower = Far(row.Lower), Upper = Far(row.Upper) }).ToList();
        if (Whole(0, 1) == 0) rows.Add(new(new double[n], Far(-Infinity), Whole(0, 1)));
        if (Whole(0, 1) == 0)
            rows.Add(new([.. program.Costs.Select(_ => (double)Whole(-3, 3))], Far(-Infinity), Far(Infinity)));
        var more = program with
        {
            Rows = [.. rows],
            Lower = [.. program.Lower.Select(Far)],
            Upper = [.. program.Upper.Select(Far)],
        };

        return Whole(0, 1) == 0 ? more : new QuadraticCase(
            [.. more.Hessian.Select(row => (double[])[.. row, 0]), new double[n + 1]],
            [.. more.Costs, 0],
            [.. more.Rows.Select(row => row with { Factors = [.. row.Factors, 0] })],
            [.. more.Lower, Far(-Infinity)],
            [.. more.Upper, Far(Infinity)]);
    }
}
