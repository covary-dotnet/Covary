using Covary.Numerics.Optimization;
using Covary.Tests;
using QuickCheck;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>What holds for every quadratic program, on random ones. A failure prints the program.</summary>
public class QuadraticProgramRules
{
    [Fact]
    public void Minimize_WhenSmall_AgreesWithEverySetOfLimitsInFractions() =>
        Property.ForAll(SmallQuadratic.Any, program =>
        {
            var expected = ExactAnswer.Of(program);
            Property.Cover(expected.Verdict == Verdict.Lowest, 40, "has a lowest point");
            Property.Cover(expected.Verdict == Verdict.Impossible, 10, "no position keeps every limit");
            Property.Cover(expected.Verdict == Verdict.Endless, 5, "falls without end");

            if (expected.Verdict == Verdict.Lowest) QuadraticAssert.Solves(program, expected);
            else QuadraticAssert.HasNoAnswer(program, expected.Verdict);
        }).CheckOn(150, turns: 3);

    [Fact]
    public void Minimize_WhenHardInSeveralWays_FindsTheAnswerThatWasChosen() =>
        Property.ForAll(ChosenProgram.Mixed(), chosen =>
        {
            Property.Assume(chosen.IsExact());
            Property.Cover(chosen.Prices.Any(price => price != 0), 50, "constraints hold it");
            Property.Cover(chosen.Apart < 1, 30, "nearly equal constraints");

            QuadraticAssert.FindsWhatWasChosen(chosen);
        }).CheckOn(100, turns: 4);

    [Fact]
    public void Minimize_WhenLarger_FindsTheAnswerThatWasChosen() =>
        Property.ForAll(ChosenProgram.With(Twist.LargeConstant | Twist.HeldAndFree, mostInputs: 25), chosen =>
        {
            Property.Assume(chosen.IsExact());

            QuadraticAssert.FindsWhatWasChosen(chosen);
        }).CheckOn(30);

    [Fact]
    public void Minimize_InOtherUnitsAndInAnotherOrder_GivesTheSameAnswer() =>
        Property.ForAll(
            SmallQuadratic.Any.SelectMany(program => Generate.Tuple(
                Generate.Constant(program),
                PowerOf2.Array(program.Inputs + 1, program.Inputs + 1),
                PowerOf2.Array(program.Rows.Length, program.Rows.Length))),
            drawn =>
            {
                // powers of 2 round nothing, so in fractions the two are the same program
                var (program, units, rowUnits) = drawn;
                int[] inputs = [.. Enumerable.Range(0, program.Inputs).OrderBy(i => units[i])];
                int[] rows = [.. Enumerable.Range(0, program.Rows.Length).OrderBy(k => rowUnits[k])];
                var other = program.InUnits(units[..^1], rowUnits, units[^1]).Reorder(inputs, rows);

                var expected = ExactAnswer.Of(program);
                if (expected.Verdict != Verdict.Lowest)
                {
                    QuadraticAssert.HasNoAnswer(other, expected.Verdict);
                    return;
                }

                var there = ExactAnswer.Of(other);
                Assert.Equal(expected.Value, there.Value / units[^1], 1e-15 * Math.Abs(expected.Value));
                QuadraticAssert.Solves(other, there);
            }).CheckOn(100);

    [Fact]
    public void Minimize_WhenTheHessianIsZero_AgreesWithLinearProgram() =>
        Property.ForAll(Generate.OneOf(SmallQuadratic.Any, RealProgram.InAnyUnits), drawn =>
        {
            var program = drawn with { Hessian = [.. drawn.Hessian.Select(row => new double[row.Length])] };
            LinearProgram? linear = null;
            var error = Record.Exception(() => linear = LinearProgram.Minimize(
                program.Costs, [.. program.Rows.Select(row => Between(row.Factors, row.Lower, row.Upper))],
                program.Lower, program.Upper));
            Property.Cover(error is null, 40, "has a lowest point");

            // it can also stop because of rounding, and that says nothing about this program
            if (error?.Message.StartsWith("No answer", StringComparison.Ordinal) == true) return;
            if (error is not null)
            {
                var isImpossible = error.Message.StartsWith("These", StringComparison.Ordinal);
                QuadraticAssert.HasNoAnswer(program, isImpossible ? Verdict.Impossible : Verdict.Endless);
                return;
            }

            // where the last digits of a limit decide between two corners, the prices say what they are worth. The
            // linear answer is rounded too, by a last digit of the largest input beside each one
            var answer = QuadraticAssert.Solves(program);
            var sizes = OptimalityJudge.Sizes.Of(
                program, answer.Position.ToArray(), answer.ShadowPrices.ToArray(), right: null);
            var digits = OptimalityJudge.LengthsAt(program, linear!.Position.ToArray())
                .Zip(program.Costs, (length, cost) => 1e-15 * length * Math.Abs(cost)).Sum();
            Assert.Equal(linear.Value, answer.Value, 2 * OptimalityJudge.RoomOfValue(program, sizes) + digits);
        }).CheckOn(100);

    [Fact]
    public void Minimize_ForPortfoliosWithCash_AlwaysFindsTheLeastRisk() =>
        Property.ForAll(RealProgram.Portfolio, program => { QuadraticAssert.Solves(program); }).CheckOn(1000);

    [Fact]
    public void Minimize_WhenCashJustPaysTheReturnAskedFor_PutsAllInCash() =>
        Property.ForAll(RealProgram.CashThatJustPays, program =>
        {
            var (money, returns) = (program.Upper[0], program.Rows[1].Factors);
            var near = QuadraticAssert.Solves(program);

            // in fractions the return can be missed by a last digit, and then the lowest point has a little in others,
            // 1e-16 of the money or more. All in cash is as right to the rounding, and so is what is between the two
            var exact = program.Inputs < 5 ? ExactAnswer.Of(program, near.Position.ToArray()) : null;
            var least = exact?.Verdict == Verdict.Lowest ? exact.Position[^1]
                : money * (1 - 3e-15 * Math.Max(1, returns[^1] / NextTo(returns)));
            Assert.InRange(near.Position[^1], least - 1e-15 * money, money);
        }).CheckOn(150);

    // how much more or less than cash the nearest of the others pays
    private static double NextTo(double[] returns) =>
        returns.Where(paid => paid != returns[^1]).Select(paid => Math.Abs(returns[^1] - paid)).DefaultIfEmpty(1).Min();

    [Fact]
    public void Minimize_ForProgramsAsPeopleTypeThem_FindsTheLowest() =>
        Property.ForAll(
            Generate.OneOf(RealProgram.Flows, RealProgram.Mixture, RealProgram.Separation, RealProgram.Control),
            program => { QuadraticAssert.Solves(program); }).CheckOn(300, turns: 2);

    [Fact]
    public void Minimize_ForProgramsInUnitsOfAnyKind_FindsTheLowest() =>
        Property.ForAll(RealProgram.InAnyUnits, program => { QuadraticAssert.Solves(program); }).CheckOn(300, turns: 2);

    private static Generator<double> PowerOf2 => Generate.Between(-30, 30).Select(power => Math.ScaleB(1, power));
}
