using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>What every answer has to pass. A failure prints the program, as a call that can be pasted.</summary>
internal static class QuadraticAssert
{
    private const string CalledImpossible = "These cannot all be true at once";
    private const string CalledEndless = "The value can fall without end";

    /// <summary>Solves the program, and checks each condition of the lowest point.</summary>
    public static QuadraticProgram Solves(
        QuadraticCase program, OptimalityJudge.Known? right = null, double bendRoom = 0, QuadraticCase? judge = null)
    {
        QuadraticProgram answer;
        try
        {
            answer = program.Minimize();
        }
        catch (CalculationException error)
        {
            throw Failure(program, $"This has an answer, but: {error.Message}");
        }

        judge ??= program;
        var x = answer.Position.ToArray()[..judge.Inputs];
        var prices = answer.ShadowPrices.ToArray()[..judge.Rows.Length];
        return OptimalityJudge.FaultOf(judge, x, answer.Value, prices, right, bendRoom) is { } fault
            ? throw Failure(program, $"{fault}\n{Describe(answer)}") : answer;
    }

    /// <summary>
    /// Solves a program to which something was added that may not matter, and checks the answer by the program without
    /// it. So a limit of 1e30 cannot make room for a wrong answer here either.
    /// </summary>
    public static void SolvesWithMore(QuadraticCase program, QuadraticCase more)
    {
        var answer = Solves(more, judge: program);
        Assert.All(answer.ShadowPrices.ToArray()[program.Rows.Length..], price => Assert.Equal(0, price));
    }

    /// <summary>
    /// Solves the program, and compares it with the known answer: the value always, and the position and the prices
    /// where only one is right and the digits settle which.
    /// </summary>
    /// <param name="compare">
    /// False if constraints are nearly the same, as a last digit in one of them moves the position and the prices then.
    /// </param>
    public static QuadraticProgram Solves(QuadraticCase program, ExactAnswer expected, bool compare = true)
    {
        var known = new OptimalityJudge.Known(expected.Position, expected.Prices);
        var answer = Solves(program, known);
        var (x, prices) = (answer.Position.ToArray(), answer.ShadowPrices.ToArray());
        IsClose("the value", answer.Value, expected.Value, Math.Max(
            RoomAt(program, expected.Position, expected.Prices, known), RoomAt(program, x, prices, known)));

        if (!compare || !expected.HasOnePosition || expected.Margin < 1e-10) return answer;
        var lengths = OptimalityJudge.LengthsAt(program, expected.Position);
        for (var i = 0; i < x.Length; i++)
        {
            // a small input beside a large one in the same constraint has 12 digits of its own
            var room = 1e-12 * Math.Abs(expected.Position[i]) + 1e-26 * lengths[i];
            IsClose($"input {i}", x[i], expected.Position[i], room);
        }

        if (!expected.HasOnePriceEach) return answer;
        for (var k = 0; k < prices.Length; k++)
            IsClose($"shadow price {k}", prices[k], expected.Prices[k],
                1e-12 * LargestDerivative(program, program.Rows[k], expected));

        return answer;

        void IsClose(string name, double actual, double right, double room)
        {
            if (!(Math.Abs(actual - right) <= room))
                throw Failure(program, $"{name} is {actual:R}, and not {right:R}\n{Describe(answer)}");
        }
    }

    /// <summary>
    /// Solves a program that was made from its answer. Where no rounding came in on the way, the value has to be that
    /// of the chosen point, and no price larger than those need. Otherwise the conditions have to do.
    /// </summary>
    public static QuadraticProgram FindsWhatWasChosen(ChosenProgram chosen)
    {
        var program = chosen.Program;
        if (!chosen.IsExact()) return Solves(program);

        var known = new OptimalityJudge.Known(chosen.Position, chosen.Prices);
        var answer = Solves(program, known);
        var right = OptimalityJudge.ValueAt(program, chosen.Position);
        var room = Math.Max(
            RoomAt(program, chosen.Position, chosen.Prices, known),
            RoomAt(program, answer.Position.ToArray(), answer.ShadowPrices.ToArray(), known));

        return Exact.Abs(right - answer.Value) > room
            ? throw Failure(program, $"The lowest value is {right.ToDouble():R}, and not {Describe(answer)}") : answer;
    }

    /// <summary>The error has to say that limits conflict, and those that it names have to conflict alone.</summary>
    public static string IsImpossible(QuadraticCase program)
    {
        var message = Throws(program, CalledImpossible);
        var named = message.Split(" and the limits of ");
        var rows = NumbersIn(named[0]);
        var inputs = named.Length > 1 ? NumbersIn(named[1]) : [];
        var alone = program with
        {
            Rows = [.. rows.Select(k => program.Rows[k])],
            Lower = [.. program.Lower.Select((limit, i) => inputs.Contains(i) ? limit : double.NegativeInfinity)],
            Upper = [.. program.Upper.Select((limit, i) => inputs.Contains(i) ? limit : double.PositiveInfinity)],
        };

        return ExactAnswer.IsPossible(alone)
            ? throw Failure(program, $"What it names can all be true: {message}") : message;
    }

    /// <summary>The error has to say that nothing stops the value.</summary>
    public static string IsEndless(QuadraticCase program) => Throws(program, CalledEndless);

    /// <summary>Checks the verdict on a program that has no answer.</summary>
    public static string HasNoAnswer(QuadraticCase program, Verdict why) =>
        why == Verdict.Impossible ? IsImpossible(program) : IsEndless(program);

    private static string Throws(QuadraticCase program, string start)
    {
        try
        {
            throw Failure(program, $"This has no answer, but: {Describe(program.Minimize())}");
        }
        catch (CalculationException error)
        {
            return error.Message.StartsWith(start, StringComparison.Ordinal) ? error.Message
                : throw Failure(program, $"It should say \"{start}\", and says: {error.Message}");
        }
    }

    private static double RoomAt(
        QuadraticCase program, double[] position, double[] prices, OptimalityJudge.Known known) =>
        OptimalityJudge.RoomOfValue(program, OptimalityJudge.Sizes.Of(program, position, prices, known));

    private static Xunit.Sdk.XunitException Failure(QuadraticCase program, string message) =>
        new($"{message}\n{program}");

    private static string Describe(QuadraticProgram answer) =>
        $"{answer.Value:R} at [{Join(answer.Position.ToArray())}] with prices [{Join(answer.ShadowPrices.ToArray())}]";

    private static string Join(double[] numbers) => string.Join(", ", numbers.Select(number => $"{number:R}"));

    private static int[] NumbersIn(string text) =>
        [.. System.Text.RegularExpressions.Regex.Matches(text, @"\d+").Select(match => int.Parse(match.Value))];

    private static double LargestDerivative(QuadraticCase program, Row row, ExactAnswer at)
    {
        var largest = 0.0;
        for (var i = 0; i < row.Factors.Length; i++)
        {
            if (row.Factors[i] == 0) continue;
            var terms = Math.Abs(program.Costs[i]);
            for (var j = 0; j < row.Factors.Length; j++) terms += Math.Abs(program.Hessian[i][j] * at.Position[j]);
            for (var k = 0; k < at.Prices.Length; k++) terms += Math.Abs(at.Prices[k] * program.Rows[k].Factors[i]);
            largest = Math.Max(largest, terms / Math.Abs(row.Factors[i]));
        }

        return largest;
    }
}
