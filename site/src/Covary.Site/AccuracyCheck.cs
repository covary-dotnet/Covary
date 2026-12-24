using System.Text.RegularExpressions;

namespace Covary.Site;

/// <summary>A kind of source, and what an agreement with it proves.</summary>
public sealed record AccuracySource(string Title, string Meaning);

/// <summary>One problem with an answer from outside Covary.</summary>
/// <param name="Name">Such as 218 numbers that a lottery drew, or the code that asks Covary.</param>
/// <param name="Digits">How many digits of Covary's answer agree, or of the worst one if there are several.</param>
/// <param name="Answer">The answer in short, if the name is code.</param>
/// <param name="Limit">What exact arithmetic reaches, once the data is rounded to doubles, if the file has it.</param>
/// <param name="Other">How many digits the other library of the check has here, if it has one.</param>
public sealed record AccuracyCase(
    string Name, double Digits, string? Answer = null, double? Limit = null, double? Other = null);

/// <summary>What a Python library reaches on the cases of a check, all of which it answers.</summary>
/// <param name="Name">With its version, such as SciPy 1.18.1.</param>
/// <param name="WorstCase">The name of the case where fewest digits agree.</param>
/// <param name="Calls">What was called for each part of the check, such as erf(x); erfc(x).</param>
public sealed record PythonLibrary(string Name, double Worst, double Typical, string WorstCase, string Calls)
{
    /// <summary>SciPy, and Python (math) for Python 3.13.14 (math).</summary>
    public static string WithoutVersion(string name) => Regex.Replace(name, @" \d[\d.]*", "");
}

/// <summary>A row of the accuracy page: many problems of one kind, against one source.</summary>
/// <param name="Area">The title of an area of the library, or of a package.</param>
/// <param name="From">The source, such as NIST.</param>
public sealed record AccuracyCheck(
    string Area, string What, AccuracySource Kind, string From, string Url, IReadOnlyList<AccuracyCase> Cases)
{
    /// <summary>What the cases are. It has to stay true whatever the build measures.</summary>
    public string? Note { get; init; }

    /// <summary>What <see cref="AccuracyCase.Other"/> is about, such as mpmath.</summary>
    public string? Other { get; init; }

    /// <summary>At most three: those with the most digits in the worst case, and then in a typical one.</summary>
    public IReadOnlyList<PythonLibrary> Python { get; init; } = [];

    /// <summary>The names of others that reach the same as the last one of <see cref="Python"/>.</summary>
    public IReadOnlyList<string> AlsoPython { get; init; } = [];

    public AccuracyCase Worst => Cases.MinBy(one => one.Digits)!;

    /// <summary>At least half of the cases reach it.</summary>
    public double Typical => Cases.Select(one => one.Digits).Order().ElementAt((Cases.Count - 1) / 2);

    /// <summary>Whether exact arithmetic reaches more in the worst case, in the digits that the page shows.</summary>
    public bool LosesDigits => Worst.Limit is { } limit && RoundDown(limit) > RoundDown(Worst.Digits);

    /// <summary>One decimal, rounded down, so that the page never shows more than was measured.</summary>
    public static string Format(double digits) => $"{RoundDown(digits):F1}";

    /// <summary>What exact arithmetic reaches in the worst case, if that is known.</summary>
    public string? LimitWords => Worst.Limit switch
    {
        null => null,
        { } limit when LosesDigits => $"Exact arithmetic on the same doubles reaches {Format(limit)}.",
        _ => "Exact arithmetic on the same doubles reaches no more.",
    };

    /// <summary>What the other library reaches in the worst case, if there is one.</summary>
    public string? OtherWords => Worst.Other is { } digits
        ? $"There, {Other} and {From} agree to {Format(digits)} digits."
        : null;

    /// <summary>The names of <see cref="AlsoPython"/> in a sentence, if there are any.</summary>
    public string? AlsoWords => AlsoPython.Count == 0
        ? null
        : $"{List(AlsoPython)} {(AlsoPython.Count == 1 ? "has" : "have")} the same digits as {Python[^1].Name}.";

    /// <summary>Which Python libraries reach more than Covary, in the digits that the page shows, if any do.</summary>
    public string? PythonWords
    {
        get
        {
            var inWorst = FindBetter(library => library.Worst, Worst.Digits);
            var inTypical = FindBetter(library => library.Typical, Typical);
            if (inWorst.SequenceEqual(inTypical)) return Say(inWorst, "the worst case, and in a typical one");

            string?[] sentences = [Say(inWorst, "the worst case"), Say(inTypical, "a typical case")];
            return string.Join(" ", sentences.Where(sentence => sentence is not null));

            static string? Say(IReadOnlyList<string> names, string where) => names.Count == 0
                ? null
                : $"{List(names)} {(names.Count == 1 ? "does" : "do")} better than Covary in {where}.";
        }
    }

    private List<string> FindBetter(Func<PythonLibrary, double> digitsOf, double ours)
    {
        var better = Python.Where(library => RoundDown(digitsOf(library)) > RoundDown(ours)).ToList();
        var names = better.Select(library => library.Name);
        if (better.Contains(Python.LastOrDefault()!)) names = names.Concat(AlsoPython);

        return [.. names.Select(PythonLibrary.WithoutVersion)];
    }

    private static string List(IReadOnlyList<string> names) =>
        names.Count == 1 ? names[0] : $"{string.Join(", ", names.SkipLast(1))} and {names[^1]}";

    private static double RoundDown(double digits) => Math.Floor(digits * 10) / 10;
}
