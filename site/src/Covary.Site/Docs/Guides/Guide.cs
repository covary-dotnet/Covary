using Covary.Site.Shared.Prose;

namespace Covary.Site.Docs.Guides;

/// <summary>A page of the guide, from site/guide: how to do one common thing, with programs in C# and F#.</summary>
/// <param name="Name">Such as FitData, for /guide/fit-data/.</param>
/// <param name="Text">The Markdown. RunExamples.cs runs its programs.</param>
public sealed record Guide(string Name, string Text)
{
    /// <summary>In the order of the menu.</summary>
    public static readonly IReadOnlyList<Guide> All =
    [
        .. new[]
            {
                "SolveEquations", "FitData", "CompareGroups", "Probability", "Calculus", "DrawCharts", "UseFsharp",
                "MoveFromMathNet",
            }
            .Select(name => new Guide(
                name, System.IO.File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "guide", $"{name}.md"))
                    .ReplaceLineEndings("\n"))), // git on Windows writes \r\n
    ];

    /// <summary>To read its title and words. A page opens it again, as writing the equations changes it.</summary>
    public MarkdownFile File { get; } = Open(Name, Text);

    public string Address => File.Address;

    public string Title => File.Title;

    /// <summary>The first paragraph, as words.</summary>
    public string Opening => MarkdownFile.TextOf(File.Document.OfType<Markdig.Syntax.ParagraphBlock>().Take(1));

    public MarkdownFile Open() => Open(Name, Text);

    private static MarkdownFile Open(string name, string text)
    {
        var file = new MarkdownFile($"Guide/{name}.md", text);

        return file.Mistakes.Count == 0 ? file : throw new InvalidOperationException(string.Join('\n', file.Mistakes));
    }
}
