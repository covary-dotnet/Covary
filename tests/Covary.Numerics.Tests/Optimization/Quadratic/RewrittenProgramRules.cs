using Covary.Numerics.Optimization;
using Covary.Tests;
using QuickCheck;
using QuickCheck.Choices;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// The same program written in several ways has the same lowest value. Each one is another problem for the solver:
/// inputs that can take each other's place, limits that say the same, or prices where the inputs were.
/// </summary>
public class RewrittenProgramRules
{
    [Fact]
    public void Minimize_ForAProgramWrittenInOtherWays_GivesTheSameValue() =>
        Property.ForAll(Programs(mostInputs: 7), chosen =>
        {
            Property.Cover(chosen.Program.Rows.Length >= chosen.Program.Inputs, 25, "as many constraints as inputs");
            HasItsValue(chosen);
        }).CheckOn(250);

    [Fact]
    public void Minimize_ForALargerProgramWrittenInOtherWays_GivesTheSameValue() =>
        Property.ForAll(Programs(mostInputs: 30), HasItsValue).CheckOn(10);

    [Fact]
    public void Minimize_InUnitsThatAreNoPowersOf2_GivesTheSameValueInThose() =>
        Property.ForAll(Generate.From(source => RewrittenProgram.Choose(Whole(source), 6)), chosen =>
        {
            // with an input of 60 minutes for an hour, a last digit is rounded in most numbers. The value of the first
            // one is known, and the last digits move it by no more than its terms
            double[] units = [60, 0.3048, 1e-3, 7, 1e4, 0.1];
            var (program, count) = (chosen.Program, chosen.Program.Rows.Length);
            var other = program with { Lower = AtLeast(program.Lower, -1e3), Upper = AtMost(program.Upper, 1e3) };
            other = other.InUnits(
                units[..program.Inputs], [.. Enumerable.Range(0, count).Select(k => units[^(k % 6 + 1)])], 1);

            var answer = QuadraticAssert.Solves(other);
            Assert.Equal(chosen.Value, answer.Value, 1e-11 * SizeOf(program));
        }).CheckOn(120);

    [Fact]
    public void Minimize_WhenAConflictIsWrittenInOtherUnits_StillNamesIt() =>
        Property.ForAll(Programs(mostInputs: 5), chosen =>
        {
            // a . x is at most the sum that the chosen position has, and in other units more than that by a hundredth
            var program = chosen.Program;
            double[] factors = [.. program.Costs.Select((_, j) => j % 3 - 1.0 + (j == 0 ? 3 : 0))];
            Row[] conflict =
                [new(factors, double.NegativeInfinity, 4), new([.. factors.Select(f => f * 0.3048)], 1.2223, 1e9)];

            QuadraticAssert.IsImpossible(program with { Rows = [.. program.Rows, .. conflict] });
        }).CheckOn(120);

    private static Generator<RewrittenProgram> Programs(int mostInputs) => Generate.From(source =>
    {
        var chosen = RewrittenProgram.Choose(Whole(source), mostInputs);
        var ways = chosen.InOtherWays(Whole(source)).ToArray();
        var way = Whole(source)(0, ways.Length);

        return way == 0 ? chosen : ways[way - 1];
    });

    private static Func<int, int, int> Whole(ChoiceSource source) =>
        (least, most) => source.Draw(Generate.Between(least, most));

    private static void HasItsValue(RewrittenProgram written)
    {
        var (_, program, value) = written;
        var answer = QuadraticAssert.Solves(program);

        Assert.Equal(value, answer.Value, 1e-13 * SizeOf(program));
        var (x, prices) = (answer.Position.ToArray(), answer.ShadowPrices.ToArray());
        Assert.InRange(QuadraticGap.Of(program, x, prices, reach: 100), 0, 1e-13);
    }

    // the terms of the value for inputs of up to 10
    private static double SizeOf(QuadraticCase program) => 1 + 100 * program.Hessian.Sum(row => row.Sum(Math.Abs))
        + 10 * program.Costs.Sum(Math.Abs);

    private static double[] AtLeast(double[] limits, double least) => [.. limits.Select(v => Math.Max(v, least))];

    private static double[] AtMost(double[] limits, double most) => [.. limits.Select(v => Math.Min(v, most))];
}
