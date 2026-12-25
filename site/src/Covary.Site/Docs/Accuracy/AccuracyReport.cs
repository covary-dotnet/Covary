using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Covary.Site.Docs.Accuracy;

/// <summary>The checks of the accuracy page, and what they were measured with.</summary>
/// <param name="System">Such as Ubuntu 24.04.3 LTS (X64).</param>
/// <param name="Runtime">Such as .NET 10.0.9.</param>
public sealed record AccuracyReport(
    IReadOnlyList<AccuracyCheck> Checks, DateOnly Date, string System, string Runtime, SourceVersion Version)
{
    /// <summary>
    /// How Covary compares with every other library in a typical case. Each sentence is here only if this measurement
    /// bears it out, and there is nothing to say if neither is.
    /// </summary>
    public string? ComparedWords
    {
        get
        {
            // the digits of a library are stored with two decimals, rounded down, so it can have 0.01 more
            var compared = Checks.Where(check => check.HighestTypical is not null).ToList();
            var isNear = compared.Count > 0 && compared.All(check => check.HighestTypical + 0.01 - check.Typical <= 1);
            var isAhead = 2 * compared.Count(check => check.MatchesEveryLibrary) > compared.Count;

            return (isNear, isAhead) switch
            {
                (true, true) => $"{Near} In more than half of them it matches or beats every library tested.",
                (true, false) => Near,
                (false, true) => "In a typical case, Covary matches or beats every library tested in more than half " +
                                 "of the tables below.",
                _ => null,
            };
        }
    }

    /// <summary>
    /// Which libraries are in the tables, and why those. The ones in most tables come first. The modules of Python
    /// itself are not among them, because nobody downloads those, and R is not a Python library.
    /// </summary>
    public string? LibraryChoiceWords
    {
        get
        {
            var names = Checks
                .SelectMany(check => check.Others)
                .Select(library => library.Name.Split(' ').TakeWhile(word => !char.IsDigit(word[0])))
                .CountBy(words => string.Join(" ", words))
                .Where(name => name.Key is not ("Python" or "R"))
                .OrderByDescending(name => name.Value)
                .ThenBy(name => name.Key, StringComparer.OrdinalIgnoreCase)
                .Select(name => name.Key)
                .ToList();

            if (names.Count == 0) return null;

            var list = names.Count == 1 ? names[0] : $"{string.Join(", ", names[..^1])} and {names[^1]}";
            return string.Format(AccuracyChecks.LibraryChoice, list);
        }
    }

    private const string Near =
        "In a typical case, Covary is within one digit of the best library in every table below.";

    /// <summary>Asks Covary everything. It takes a second or two.</summary>
    /// <exception cref="AccuracyException">Covary has no answer, a file is damaged, or git does not run.</exception>
    public static AccuracyReport Measure() => new(
        new AccuracyChecks(Path.Combine(AppContext.BaseDirectory, "accuracy")).Measure(),
        DateOnly.FromDateTime(DateTime.UtcNow),
        $"{RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture})",
        RuntimeInformation.FrameworkDescription,
        SourceVersion.Read());
}

/// <summary>Why there are no numbers for the accuracy page. The message names the problem or the file.</summary>
public sealed class AccuracyException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>Which source of Covary this program was built from.</summary>
/// <param name="Commit">All 40 characters.</param>
/// <param name="IsPushed">Whether GitHub has the commit, as far as this copy of the repository knows.</param>
/// <param name="HasChanges">Whether src or site has changes that are not in the commit.</param>
public sealed record SourceVersion(string Commit, bool IsPushed, bool HasChanges)
{
    public string ShortCommit => Commit[..8];

    /// <summary>What to add after the commit, or nothing for the site that is published.</summary>
    public string Remark => (IsPushed, HasChanges) switch
    {
        (true, false) => "",
        (true, true) => ", with changes that are not committed",
        (false, false) => ", which is not on GitHub",
        (false, true) => ", which is not on GitHub, and with changes that are not committed",
    };

    public static SourceVersion Read() => new(
        RunGit("rev-parse", "HEAD"),
        // GitHub Actions keeps the commit of a pull request under pull
        RunGit("for-each-ref", "--contains=HEAD", "refs/remotes/origin", "refs/remotes/pull") != "",
        RunGit("status", "--porcelain", "--", ":/src", ":/site") != "");

    private static string RunGit(params string[] arguments)
    {
        using var git = Process.Start(new ProcessStartInfo("git", arguments) { RedirectStandardOutput = true })!;
        var output = git.StandardOutput.ReadToEnd().Trim();
        git.WaitForExit();

        return git.ExitCode == 0
            ? output
            : throw new AccuracyException($"The accuracy page names a commit, and git {arguments[0]} failed");
    }
}
