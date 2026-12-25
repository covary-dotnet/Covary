namespace Covary.Site;

/// <summary>One problem with an answer from outside Covary.</summary>
/// <param name="Name">Such as 218 numbers that a lottery drew, or the code that asks Covary.</param>
/// <param name="Digits">How many digits of Covary's answer agree, or of the worst one if there are several.</param>
/// <param name="Answer">The answer in short, if the name is code.</param>
/// <param name="Limit">What exact arithmetic reaches, once the data is rounded to doubles, if the file has it.</param>
public sealed record AccuracyCase(string Name, double Digits, string? Answer = null, double? Limit = null)
{
    /// <summary>Why Covary throws and gives no answer, in a few words, or null if it answers.</summary>
    public string? Refusal { get; private init; }

    /// <summary>
    /// A case that Covary refuses, because its answer might be bad. That is not a wrong answer with 0 digits, but it
    /// counts as lower than any answer, so that a typical case never looks better for it.
    /// </summary>
    public static AccuracyCase Refused(string name, string why) =>
        new(name, double.NegativeInfinity) { Refusal = why };
}

/// <summary>What a Python library reaches on the cases of a check, all of which it answers.</summary>
/// <param name="Name">With its version, such as SciPy 1.18.1.</param>
/// <param name="WorstCase">The name of the case where fewest digits agree.</param>
/// <param name="Calls">What was called for each part of the check, such as erf(x); erfc(x).</param>
public sealed record PythonLibrary(string Name, double Worst, double Typical, string WorstCase, string Calls);

/// <summary>A row of the accuracy page: many problems of one kind, against one source.</summary>
/// <param name="Area">The title of an area of the library, or of a package.</param>
/// <param name="Kind">The kind of source, such as Certified values.</param>
/// <param name="From">The source, such as NIST.</param>
public sealed record AccuracyCheck(
    string Area, string What, string Kind, string From, string Url, IReadOnlyList<AccuracyCase> Cases)
{
    /// <summary>What the cases are. It has to stay true whatever the build measures.</summary>
    public string? Note { get; init; }

    /// <summary>At most three: those with the most digits in the worst case, and then in a typical one.</summary>
    public IReadOnlyList<PythonLibrary> Python { get; init; } = [];

    /// <summary>The names of others that reach the same as the last one of <see cref="Python"/>.</summary>
    public IReadOnlyList<string> AlsoPython { get; init; } = [];

    /// <summary>
    /// The most digits in a typical case, of all the Python libraries that answer every case. It can be from one that
    /// is not in <see cref="Python"/> because of its worst case. Null if there is no such library.
    /// </summary>
    public double? HighestTypical { get; init; }

    /// <summary>What one of <see cref="Python"/> does in its other cases, if a single case makes it look bad.</summary>
    public string? PythonNote { get; init; }

    /// <summary>What to say in place of the worst case, if every one has all the digits.</summary>
    public string NothingLost =>
        $"Every {(RefusedCount is null ? "" : "other ")}case has all {AgreeingDigits.Most} digits.";

    /// <summary>The lowest of the cases that Covary answers.</summary>
    public AccuracyCase Worst => Cases.Where(one => one.Refusal is null).MinBy(one => one.Digits)!;

    /// <summary>At least half of the cases reach it. One that Covary refuses does not.</summary>
    public double Typical => Cases.Select(one => one.Digits).Order().ElementAt((Cases.Count - 1) / 2);

    /// <summary>One decimal, rounded down, so that the page never shows more than was measured.</summary>
    public static string Format(double digits) => $"{RoundDown(digits):F1}";

    private IReadOnlyList<AccuracyCase> Refused => [.. Cases.Where(one => one.Refusal is not null)];

    /// <summary>How many cases Covary refuses, to go under its name, or null if it answers them all.</summary>
    public string? RefusedCount => Refused.Count == 0 ? null : $"refuses {Refused.Count:N0} of {Cases.Count:N0}";

    /// <summary>Which cases Covary refuses and why, or null if it answers them all.</summary>
    public string? RefusedWords => Refused.Count == 0
        ? null
        : string.Join(" ", Refused.Select(one => $"Covary refuses {one.Name}, because {one.Refusal}."));

    /// <summary>What exact arithmetic reaches in the worst case, in the digits that the page shows, if known.</summary>
    public string? LimitWords => Worst.Limit switch
    {
        null => null,
        { } limit when RoundDown(limit) > RoundDown(Worst.Digits) =>
            $"Exact arithmetic on the same doubles reaches {Format(limit)}.",
        _ => "Exact arithmetic on the same doubles reaches no more.",
    };

    public string? AlsoWords => AlsoPython.Count == 0
        ? null
        : $"The same digits as {Python[^1].Name}: {string.Join(", ", AlsoPython)}.";

    private static double RoundDown(double digits) => Math.Floor(digits * 10) / 10;
}
