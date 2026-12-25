using System.Text.RegularExpressions;
using Markdig.Extensions.Mathematics;
using Markdig.Renderers.Html;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace Covary.Site.Shared.Prose;

/// <summary>The rules for writing a page. Breaking one would give a wrong page without a warning.</summary>
internal static class MarkdownRules
{
    public static IEnumerable<Mistake> Check(string file, MarkdownDocument document)
    {
        IEnumerable<(MarkdownObject Place, string Message)> mistakes =
        [
            .. CheckHeadings(document),
            .. CheckBlocks(document),
            .. CheckDollars(document),
            .. CheckTags(document),
            .. CheckDetails(document),
            .. CheckLinks(document),
            .. CheckAddresses(document),
            .. CheckNames(document),
        ];

        return mistakes.Select(mistake => new Mistake(file, mistake.Place.Line + 1, mistake.Message));
    }

    private static IEnumerable<(MarkdownObject, string)> CheckHeadings(MarkdownDocument document)
    {
        var title = document.FirstOrDefault() as HeadingBlock;
        if (title is not { Level: 1 }) yield return (document, "start the file with a # title");

        var level = 1;
        foreach (var heading in document.Descendants<HeadingBlock>())
        {
            if (heading.Level == 1 && heading != title)
                yield return (heading, "a page has one # title, so use ## here");
            if (heading.Level > level + 1)
                yield return (heading, $"use {new string('#', level + 1)} here, so that no level is skipped");
            if (string.IsNullOrWhiteSpace(MarkdownFile.TextOf(heading.Inline!)))
                yield return (heading, "this heading has no words");
            if (heading.Level <= 2 && heading.Inline!.Descendants<MathInline>().Any(HasCommands))
                yield return (heading, "a list shows this heading as plain words. $np$ works there, but not $x^2$");

            level = heading.Level;
        }
    }

    /// <summary>Whether an equation reads badly as plain words, as x^2 does.</summary>
    private static bool HasCommands(MathInline equation) => equation.Content.AsSpan().ContainsAny(@"\^_{}");

    /// <summary>Checks code, and equations between $$, which are fenced in the same way.</summary>
    private static IEnumerable<(MarkdownObject, string)> CheckBlocks(MarkdownDocument document)
    {
        foreach (var block in document.Descendants<FencedCodeBlock>())
        {
            if (!IsClosed(block))
                yield return (block, $"close this block with {FenceOf(block)} on a line of its own");
            else if (block is MathBlock && LinesOf(block).Any(string.IsNullOrWhiteSpace))
                yield return (block, "an equation has no blank lines. Close it with $$ before the next words");

            if (block.Info != "csharp" && block.Info?.ToLowerInvariant() is "cs" or "c#" or "csharp")
                yield return (block, $"write csharp instead of {block.Info}, so that this code runs");
        }
    }

    /// <summary>A block without an end runs on to the end of a later one, so it holds the start of that one.</summary>
    public static bool IsClosed(FencedCodeBlock block) =>
        block.ClosingFencedCharCount > 0
        && !LinesOf(block).Any(line => line.StartsWith(FenceOf(block)));

    private static string[] LinesOf(FencedCodeBlock block) => block.Lines.ToString().Split('\n');

    private static string FenceOf(FencedCodeBlock block) => new(block.FencedChar, block.OpeningFencedCharCount);

    private static IEnumerable<(MarkdownObject, string)> CheckDollars(MarkdownDocument document) => document
        .Descendants<LiteralInline>()
        .Where(HasStrayDollar)
        .Select(words => ((MarkdownObject)words,
            "this $ is not part of an equation. "
            + @"Write $x$ on one line without spaces inside, $$ on a line of its own, or \$"));

    /// <summary>A price such as $5 is fine. Any other $ in the words was meant to open or close an equation.</summary>
    private static bool HasStrayDollar(LiteralInline words)
    {
        // after \$, the text starts with a dollar that is meant as one
        var text = words.Content.ToString()[(words.IsFirstCharacterEscaped ? 1 : 0)..];
        return Regex.IsMatch(text, @"\$(?!\d)");
    }

    private static IEnumerable<(MarkdownObject, string)> CheckTags(MarkdownDocument document) => document
        .Descendants<HtmlInline>()
        .Select(html => ((MarkdownObject)html,
            $"{html.Tag} is read as HTML. For a smaller-than sign, put a space after <, or use backticks"));

    /// <summary>The only HTML in a lesson is a proof or hint to open.</summary>
    private static IEnumerable<(MarkdownObject, string)> CheckDetails(MarkdownDocument document)
    {
        var blocks = document.Descendants<HtmlBlock>().ToList();
        foreach (var block in blocks)
        {
            if (!Regex.IsMatch(block.Lines.ToString(), @"^(\s|</?details>|<summary>.*</summary>)*$"))
                yield return (block, "only <details> and <summary> work as HTML, with a blank line after them");
            if (Regex.IsMatch(block.Lines.ToString(), @"\$\D"))
                yield return (block, "an equation does not work in a summary, so put it below");
        }

        var html = string.Concat(blocks.Select(block => block.Lines.ToString()));
        if (Regex.Count(html, "<details>") > Regex.Count(html, "</details>"))
        {
            var last = blocks.Last(block => block.Lines.ToString().Contains("<details>"));
            yield return (last, "close this with </details>, after a blank line");
        }
    }

    private static IEnumerable<(MarkdownObject, string)> CheckLinks(MarkdownDocument document) => document
        .Descendants<LinkInline>()
        .Where(link => string.IsNullOrWhiteSpace(MarkdownFile.TextOf(link)))
        .Select(link => ((MarkdownObject)link, "this link has no words"));

    /// <summary>An address in angle brackets is a link on the page, but has no words for a title or a search.</summary>
    private static IEnumerable<(MarkdownObject, string)> CheckAddresses(MarkdownDocument document) => document
        .Descendants<AutolinkInline>()
        .Select(link => ((MarkdownObject)link,
            $"a heading or a search would leave out {link.Url}. Write [words]({link.Url})"));

    private static IEnumerable<(MarkdownObject, string)> CheckNames(MarkdownDocument document) => document
        .Descendants()
        .Where(node => node.TryGetAttributes()?.Id is not null)
        .GroupBy(node => node.GetAttributes().Id)
        .SelectMany(nodes => nodes.Skip(1))
        .Select(node => (node, $"#{node.GetAttributes().Id} is already the name of something on this page"));
}
