using System.Diagnostics;
using Covary.Lessons;
using Covary.Site.Learn.Parts;
using Covary.Site.Shared;
using Covary.Site.Shared.Maths;
using Covary.Site.Shared.Prose;
using Markdig.Extensions.Mathematics;
using Markdig.Helpers;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace Covary.Site.Learn;

/// <summary>Makes each lesson ready for its page: writes its equations, runs its code and follows its links.</summary>
/// <param name="createLesson">Gives the compiled code of a file, by the name of the file.</param>
internal sealed class LessonBuilder(
    ContentFolder content,
    Contents contents,
    Func<string, Lesson> createLesson,
    EquationWriter equations,
    PageWriter writer)
{
    private readonly List<Mistake> _mistakes = [];

    /// <summary>What to fix in the lessons so far.</summary>
    public IReadOnlyList<Mistake> Mistakes => _mistakes;

    /// <param name="published">The files that get a page, which a link can lead to.</param>
    public void Prepare(MarkdownFile file, IReadOnlySet<MarkdownFile> published)
    {
        WriteEquations(file);
        RunCode(file);
        FollowLinks(file, published);
    }

    /// <summary>Puts the HTML of each equation in its place.</summary>
    private void WriteEquations(MarkdownFile file)
    {
        foreach (var equation in file.Equations)
        {
            try
            {
                if (equation is MathBlock block && MarkdownRules.IsClosed(block))
                    Replace(block, equations.Write(block));
                if (equation is MathInline inline) inline.ReplaceBy(new HtmlInline(equations.Write(inline)));
            }
            catch (EquationException problem)
            {
                _mistakes.Add(new Mistake(file.Name, problem.Line, problem.Message));
            }
        }
    }

    /// <summary>Puts what each csharp block showed below its code.</summary>
    private void RunCode(MarkdownFile file)
    {
        if (TryRun(file, chosen: [], "") is not { } done) return;

        CheckSliders(file, done);

        var steps = done.ToDictionary(step => step.Line);
        var blocks = file.Document
            .Descendants<FencedCodeBlock>()
            .Where(block => block.Info == "csharp" && MarkdownRules.IsClosed(block))
            .ToList();

        foreach (var block in blocks)
        {
            // Markdig counts from 0 and starts at the backticks, so the code starts two lines later
            if (steps.TryGetValue(block.Line + 2, out var step)) Replace(block, WriteStep(block, step));
            else Report(file, block, "this code did not run. Start its ``` at the left edge");
        }
    }

    /// <summary>Moves each slider to its ends, so that a reader does not find that the code fails there.</summary>
    private void CheckSliders(MarkdownFile file, IReadOnlyList<LessonStep> steps)
    {
        SliderRange[] sliders = [.. steps.SelectMany(step => step.Sliders)];
        foreach (var (i, slider) in sliders.Index())
        {
            foreach (var end in new[] { slider.From, slider.To })
            {
                var chosen = sliders.Select((other, j) => i == j ? end : other.Start);
                var place = $"with {slider.Label} at {end}, ";
                if (TryRun(file, [.. chosen], place) is not { } moved) continue;

                // the page keeps the sliders that it was built with, and gives them their values in that order
                foreach (var (now, before) in moved.Zip(steps))
                {
                    if (!now.Sliders.SequenceEqual(before.Sliders))
                        _mistakes.Add(new Mistake(file.Name, now.Line, $"{place}this block has other sliders"));
                }
            }
        }
    }

    /// <summary>What each block showed, or null after a mistake.</summary>
    private IReadOnlyList<LessonStep>? TryRun(MarkdownFile file, IReadOnlyList<double> chosen, string place)
    {
        var lesson = createLesson(file.Name);
        try
        {
            lesson.Run(chosen);
            return lesson.Steps;
        }
        catch (Exception problem)
        {
            var line = FindLine(problem) ?? lesson.Steps[^1].Line;
            _mistakes.Add(new Mistake(file.Name, line, place + problem.Message));
            return null;
        }
    }

    /// <summary>The line of the Markdown that threw, even if the exception comes from inside the library.</summary>
    private static int? FindLine(Exception problem) => new StackTrace(problem, fNeedFileInfo: true)
        .GetFrames()
        .FirstOrDefault(frame => frame.GetFileName()?.EndsWith(".md") ?? false)
        ?.GetFileLineNumber();

    private string WriteStep(FencedCodeBlock block, LessonStep step) =>
        writer.Write<CodeStep>((nameof(CodeStep.Block), block), (nameof(CodeStep.Step), step));

    private static void Replace(Block block, string html)
    {
        var parent = block.Parent!;
        parent[parent.IndexOf(block)] = new HtmlBlock(null) { Lines = new StringLineGroup(html) };
    }

    /// <summary>Turns links to Markdown files into addresses on the site.</summary>
    private void FollowLinks(MarkdownFile file, IReadOnlySet<MarkdownFile> published)
    {
        foreach (var link in file.Document.Descendants<LinkInline>())
        {
            var url = link.Url ?? "";
            if (IsOutside(url)) continue;

            var section = url.Split('#').ElementAtOrDefault(1);

            if (url == "")
                Report(file, link, "this link has no address");
            else if (content.Follow(file, url) is not { } target)
                Report(file, link, $"there is no page at {url}");
            else if (!published.Contains(target))
                Report(file, link, $"{target.Name} is a draft, because Index.md does not list it");
            else if (section is null)
                link.Url = target.Address;
            else if (!target.Ids.Contains(section))
                Report(file, link, $"{target.Name} has nothing called #{section}");
            else if (target != content.Home)
                link.Url = $"{target.Address}#{section}";
            else if (contents.Subjects.Any(subject => subject.Address == $"/{section}/"))
                link.Url = $"/{section}/";
            else
                Report(file, link, $"#{section} has no page, because Index.md lists no lesson under it");
        }
    }

    private static bool IsOutside(string url) =>
        Uri.TryCreate(url, UriKind.Absolute, out var address) && address.Scheme is "https" or "http" or "mailto";

    private void Report(MarkdownFile file, MarkdownObject place, string message) =>
        _mistakes.Add(new Mistake(file.Name, place.Line + 1, message));
}
