using Complex = System.Numerics.Complex;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Answers;

/// <summary>One call of Covary, and how to judge its answer if that is known beforehand.</summary>
internal sealed class Question
{
    /// <summary>For <c>known</c>, where an error is the right answer.</summary>
    public const string NoAnswer = "no answer";

    /// <summary>For <c>known</c>, where the error has to say that no position keeps every limit.</summary>
    public const string Impossible = "no answer, as the limits conflict";

    /// <summary>For <c>known</c>, where the error has to say that the value falls without end.</summary>
    public const string Endless = "no answer, as the value falls without end";

    private readonly string _inputs;
    private readonly Func<double[]> _call;
    private readonly Func<double[], bool>? _isRight;
    private readonly string _known;
    private readonly double _within;

    private Question(
        string inputs, string code, Func<double[]> call, Func<double[], bool>? isRight, string known, double within)
    {
        (_inputs, Code, _call, _isRight, _known, _within) = (inputs, code, call, isRight, known, within);
    }

    /// <summary>The call with its inputs, on one line, which can be pasted into a test.</summary>
    public string Code { get; }

    /// <summary>
    /// Asks <paramref name="call"/> with the given inputs, such as <c>Ask(new { x = 2.0 }, q => Math.Sqrt(q.x))</c>.
    /// The table then shows <c>Math.Sqrt(2)</c>.
    /// </summary>
    /// <param name="known">
    /// The right answer, or null if nobody knows it. <see cref="NoAnswer"/>, <see cref="Impossible"/> and
    /// <see cref="Endless"/> ask for an error.
    /// </param>
    /// <param name="within">The error that is allowed, as a share of each number.</param>
    /// <param name="isRight">Judges the answer where more than one is right.</param>
    public static Question Ask<T>(
        T inputs, Func<T, object> call, object? known = null, double within = 1e-9,
        Func<double[], bool>? isRight = null, [CallerArgumentExpression(nameof(call))] string code = "")
    {
        var values = typeof(T).GetProperties().ToDictionary(
            property => property.Name, property => Literal.Of(property.GetValue(inputs)));

        // "q => f(q.x)" becomes "f(2)"
        var lambda = code.Split("=>", 2);
        var body = Regex.Replace(lambda[1], @"\s+", " ").Trim().Replace("( ", "(");
        body = Regex.Replace(body, $@"\b{lambda[0].Trim()}\.(\w+)", match => values[match.Groups[1].Value]);

        if (known is not (null or string))
        {
            var expected = Numbers(known);
            isRight ??= found => Close(found, expected, within);
        }

        return new Question(
            string.Join("; ", values.Values), body, () => Numbers(call(inputs)), isRight,
            known is null or string ? known as string ?? "" : Literal.Of(Numbers(known)), within);
    }

    public Answer Answer(string area)
    {
        double[] numbers = [];
        Exception? error = null;
        try
        {
            numbers = _call();
        }
        catch (Exception exception) when (exception is not NotSupportedException) // which Numbers throws
        {
            error = exception;
        }

        bool? isRight = _known == NoAnswer ? error is CalculationException
            : _known == Impossible ? HasMessage("These cannot all be true at once")
            : _known == Endless ? HasMessage("The value can fall without end")
            : _isRight is null ? null
            : error is null && _isRight(numbers);
        var message = error is null ? null : $"{error.GetType().Name}: {error.Message}";
        return new Answer(area, _inputs, numbers, message, isRight, _known, _within);

        bool HasMessage(string start) =>
            error is CalculationException && error.Message.StartsWith(start, StringComparison.Ordinal);
    }

    /// <summary>Beside 1e10 a small number keeps only about six decimals, so a share alone is too strict.</summary>
    public static bool Close(double[] found, double[] expected, double within)
    {
        var largest = expected.Select(Math.Abs).Where(double.IsFinite).DefaultIfEmpty().Max();
        return found.Length == expected.Length && found.Zip(expected).All(pair =>
            pair.First.Equals(pair.Second)
            || Math.Abs(pair.First - pair.Second) <= within * Math.Abs(pair.Second) + 1e-14 * largest);
    }

    private static double[] Numbers(object answer) => answer switch
    {
        double number => [number],
        int number => [number],
        double[] numbers => numbers,
        Vector<double> vector => vector.ToArray(),
        Matrix<double> matrix => [.. Literal.RowsOf(matrix).SelectMany(row => row)],
        Complex[] numbers => [.. numbers.SelectMany(number => new[] { number.Real, number.Imaginary })],
        _ => throw new NotSupportedException($"An answer cannot be a {answer.GetType().Name} yet"),
    };
}
