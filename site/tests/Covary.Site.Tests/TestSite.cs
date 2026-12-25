using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Covary.Lessons;
using Covary.Site.Build;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared.Prose;

namespace Covary.Site.Tests;

/// <summary>Builds a small site from Markdown inside a test.</summary>
internal static class TestSite
{
    private const string Index = """
        # Learn maths

        ## Probability

        - [Coin flips](Learn/Probability/CoinFlips.md) Heads or tails.
        """;

    public static readonly LibraryPackage Package = new("Covary.Shapes", "For shapes.", "var one = 1;", []);

    private static readonly Lazy<IReadOnlyList<LibraryPackage>> AllPackages =
        new(() => LibraryReader.ReadPackages(FindFolder("src")));

    /// <summary>The real packages. Reading them takes a second or two, so the tests share them.</summary>
    public static IReadOnlyList<LibraryPackage> Library => AllPackages.Value;

    private static readonly Lazy<AccuracyReport> MeasuredAccuracy = new(AccuracyReport.Measure);

    /// <summary>What Covary reaches on this computer. The tests share it, as it takes a second or two.</summary>
    public static AccuracyReport Accuracy => MeasuredAccuracy.Value;

    private static readonly Lazy<SiteResult> BuiltLibrary = new(() => Build([("Index.md", "# Learn maths")], Library));

    /// <summary>The site of the real packages, with no lesson. It takes many seconds, so the tests share it.</summary>
    public static SiteResult LibrarySite => BuiltLibrary.Value;

    public static SiteResult Build(params (string Name, string Text)[] files) => Build(files, withDrafts: false);

    public static SiteResult Build(
        (string Name, string Text)[] files,
        bool withDrafts,
        IReadOnlyList<LibraryType>? library = null)
    {
        var content = new ContentFolder(files.Select(file => new MarkdownFile(file.Name, file.Text)));

        return SiteBuilder.Build(
            content,
            Compile(files),
            [Package with { Types = library ?? [] }],
            Accuracy,
            withDrafts);
    }

    public static SiteResult Build((string Name, string Text)[] files, IReadOnlyList<LibraryPackage> packages) =>
        SiteBuilder.Build(
            new ContentFolder(files.Select(file => new MarkdownFile(file.Name, file.Text))),
            Compile(files),
            packages,
            Accuracy,
            withDrafts: false);

    /// <summary>The method that gives the compiled code of a file, by the name of the file.</summary>
    public static Func<string, Lesson> Compile((string Name, string Text)[] files)
    {
        var (createLesson, errors) = LessonCompiler.Compile(files);
        Assert.Empty(errors);

        return createLesson!;
    }

    /// <summary>The compiler's errors in the code of one file.</summary>
    public static IEnumerable<string> FindErrors(string name, string text) =>
        LessonCompiler.Compile([(name, text)]).Errors.Select(error => error.ToString());

    /// <summary>The HTML of a page without its classes and places to break a line, which belong to the look.</summary>
    public static string ReadPage(SiteResult site, string address)
    {
        var html = Regex.Replace(site.Pages[address], "\\s+class=\"[^\"]*\"|<wbr>", "");
        return Regex.Replace(Regex.Replace(html, "\\s+", " "), " ?(<|/?>) ?", "$1").Replace("/>", ">");
    }

    /// <summary>The page of a lesson called Learn/Probability/CoinFlips.md, on a site with nothing else.</summary>
    public static string BuildLesson(string text)
    {
        var site = Build(("Index.md", Index), ("Learn/Probability/CoinFlips.md", text));
        Assert.Empty(site.Mistakes);

        return ReadPage(site, "/probability/coin-flips/");
    }

    /// <summary>The mistakes in that lesson.</summary>
    public static IEnumerable<string> FindMistakes(string text) =>
        Build(("Index.md", Index), ("Learn/Probability/CoinFlips.md", text))
            .Mistakes
            .Select(mistake => mistake.ToString());

    /// <param name="name">Such as src, which is a folder of the repository.</param>
    public static string FindFolder(string name) =>
        Path.Combine(Path.GetDirectoryName(FindThisFile())!, "../../..", name);

    // a default value is the file of the caller, so only a call from this file gives this one
    private static string FindThisFile([CallerFilePath] string file = "") => file;
}
