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

/// <summary>A row of the accuracy page: many problems of one kind, against one source.</summary>
/// <param name="Area">The title of an area of the library, or of a package.</param>
/// <param name="From">The source, such as NIST.</param>
public sealed record AccuracyCheck(
    string Area, string What, AccuracySource Kind, string From, string Url, IReadOnlyList<AccuracyCase> Cases)
{
    /// <summary>What the cases are. It has to stay true whatever the build measures.</summary>
    public string? Note { get; init; }

    /// <summary>What <see cref="AccuracyCase.Other"/> is about, such as SciPy.</summary>
    public string? Other { get; init; }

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

    private static double RoundDown(double digits) => Math.Floor(digits * 10) / 10;
}
