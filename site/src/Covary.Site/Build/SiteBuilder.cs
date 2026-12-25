using System.Diagnostics;
using Covary.Lessons;
using Covary.Site.Docs;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Guides;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Learn.Parts;
using Covary.Site.Search;
using Covary.Site.Shared;
using Covary.Site.Shared.Maths;
using Covary.Site.Shared.Pages;
using Covary.Site.Shared.Prose;
using Markdig.Extensions.Mathematics;
using Markdig.Helpers;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace Covary.Site.Build;

/// <param name="Pages">The HTML of each page, by its address. Empty if there are mistakes.</param>
/// <param name="Drafts">The lessons that Index.md does not list, by address, whether they are built or not.</param>
/// <param name="EmptySubjects">The names of the subjects that no page shows, because they have no lesson.</param>
/// <param name="Mistakes">Everything to fix first.</param>
public sealed record SiteResult(
    IReadOnlyDictionary<string, string> Pages,
    IReadOnlyList<string> Drafts,
    IReadOnlyList<string> EmptySubjects,
    IReadOnlyList<Mistake> Mistakes);

/// <summary>Turns the content folder and the library into pages.</summary>
public sealed class SiteBuilder
{
    private readonly ContentFolder _content;
    private readonly Contents _contents;
    private readonly Func<string, Lesson> _createLesson;
    private readonly IReadOnlyList<LibraryPackage> _library;
    private readonly AccuracyReport? _accuracy;
    private readonly PageWriter _writer;
    private readonly bool _withLessons;
    private readonly EquationWriter _equations;
    private readonly List<Mistake> _mistakes = [];

    private SiteBuilder(
        ContentFolder content,
        Func<string, Lesson> createLesson,
        IReadOnlyList<LibraryPackage> library,
        AccuracyReport? accuracy,
        PageWriter writer,
        bool withLessons,
        EquationWriter equations)
    {
        _equations = equations;
        _content = content;
        _contents = new Contents(content);
        _createLesson = createLesson;
        _library = library;
        _accuracy = accuracy;
        _writer = writer;
        _withLessons = withLessons;
    }

    /// <param name="content">The Markdown files.</param>
    /// <param name="createLesson">Gives the compiled code of a file, by the name of the file.</param>
    /// <param name="library">The packages, whose types get a page each.</param>
    /// <param name="accuracy">What the accuracy page shows. Only a preview may leave out the page, with null.</param>
    /// <param name="withDrafts">Also builds lessons that Index.md does not list, and accepts PLACEHOLDER text.</param>
    /// <param name="withLessons">Writes the lessons too. Without them, the home page is about the library.</param>
    public static SiteResult Build(
        ContentFolder content,
        Func<string, Lesson> createLesson,
        IReadOnlyList<LibraryPackage> library,
        AccuracyReport? accuracy,
        bool withDrafts,
        bool withLessons = true)
    {
        var equations = new EquationWriter();
        using var writer = new PageWriter(new SiteSetup(withLessons, library, equations));
        return new SiteBuilder(content, createLesson, library, accuracy, writer, withLessons, equations)
            .Build(withDrafts);
    }

    private SiteResult Build(bool withDrafts)
    {
        if (_withLessons) _mistakes.AddRange(_contents.Mistakes);

        // a lesson that is not finished does not hold up a site without lessons
        var published = _content.Files
            .Where(file => _withLessons && (withDrafts || !IsDraft(file)))
            .ToHashSet();

        foreach (var file in published)
        {
            _mistakes.AddRange(file.Mistakes);
            if (!withDrafts) _mistakes.AddRange(file.FindPlaceholders());

            WriteEquations(file);
            RunCode(file);
            FollowLinks(file, published);
        }

        CheckAddresses(published);

        if (_mistakes.Count > 0)
            return new SiteResult(
                new Dictionary<string, string>(),
                [],
                [],
                [.. _mistakes.OrderBy(mistake => mistake.File).ThenBy(mistake => mistake.Line)]);

        List<string> drafts = _withLessons ? [.. _content.Files.Where(IsDraft).Select(file => file.Address)] : [];
        string[] empty = _withLessons ? [.. _contents.EmptySubjects.Select(subject => subject.Name)] : [];

        return new SiteResult(WritePages(published), drafts, empty, []);
    }

    private bool IsLesson(MarkdownFile file) => file != _content.Home;

    private bool IsDraft(MarkdownFile file) => IsLesson(file) && _contents.Find(file) is null;

    private Dictionary<string, string> WritePages(IEnumerable<MarkdownFile> published)
    {
        var lessons = _withLessons ? published.Where(IsLesson).ToList() : [];
        var pages = new Dictionary<string, string>
        {
            [SearchPage.Address] = _writer.Write<SearchPage>(
                (nameof(SearchPage.Library), _library),
                (nameof(SearchPage.Index), SearchIndex.Write(lessons, _contents, _library)),
                (nameof(Contents), _contents)),
            [NotFoundPage.Address] = _writer.Write<NotFoundPage>(),
            [PrivacyPage.Address] = _writer.Write<PrivacyPage>(),
        };

        if (_withLessons) WriteLessons(pages, lessons);
        else pages.Add(_content.Home.Address, _writer.Write<FrontPage>((nameof(FrontPage.Library), _library)));

        WriteLibrary(pages);
        return pages;
    }

    private void WriteLessons(Dictionary<string, string> pages, IEnumerable<MarkdownFile> lessons)
    {
        var withContents = (nameof(Contents), _contents);
        pages.Add(_content.Home.Address, _writer.Write<HomePage>(
            (nameof(HomePage.Home), _content.Home),
            (nameof(HomePage.Equations), _equations),
            withContents));
        pages.Add(LearnPage.Address, _writer.Write<LearnPage>(withContents));

        foreach (var subject in _contents.Subjects)
        {
            pages[subject.Address] = _writer.Write<SubjectPage>((nameof(SubjectPage.Subject), subject), withContents);
        }

        foreach (var lesson in lessons)
        {
            pages[lesson.Address] = _writer.Write<LessonPage>((nameof(LessonPage.Lesson), lesson), withContents);
        }
    }

    private void WriteLibrary(Dictionary<string, string> pages)
    {
        pages.Add(GettingStartedPage.Address, _writer.Write<GettingStartedPage>(
            (nameof(GettingStartedPage.Library), _library)));
        pages.Add(GuidesPage.Address, _writer.Write<GuidesPage>());
        foreach (var guide in Guide.All)
        {
            pages.Add(guide.Address, _writer.Write<GuidePage>((nameof(GuidePage.Guide), guide)));
        }

        pages.Add(LibraryPage.Address, _writer.Write<LibraryPage>((nameof(LibraryPage.Library), _library)));
        if (_accuracy is not null)
            pages.Add(AccuracyPage.Address, _writer.Write<AccuracyPage>(
                (nameof(AccuracyPage.Library), _library),
                (nameof(AccuracyPage.Report), _accuracy)));

        foreach (var package in _library)
        {
            pages.Add(package.Address, _writer.Write<PackagePage>((nameof(PackagePage.Package), package)));

            foreach (var area in package.Areas)
            {
                if (area.Name != "")
                    pages.Add(area.Address, _writer.Write<AreaPage>((nameof(AreaPage.Area), area)));

                foreach (var type in area.Types)
                {
                    pages.Add(type.Address, _writer.Write<TypePage>(
                        (nameof(TypePage.Type), type),
                        (nameof(TypePage.Area), area)));
                }
            }
        }
    }

    /// <summary>Puts the HTML of each equation in its place.</summary>
    private void WriteEquations(MarkdownFile file)
    {
        foreach (var equation in file.Equations)
        {
            try
            {
                if (equation is MathBlock block && MarkdownRules.IsClosed(block))
                    Replace(block, _equations.Write(block));
                if (equation is MathInline inline) inline.ReplaceBy(new HtmlInline(_equations.Write(inline)));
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
        var lesson = _createLesson(file.Name);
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
        _writer.Write<CodeStep>((nameof(CodeStep.Block), block), (nameof(CodeStep.Step), step));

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
            else if (_content.Follow(file, url) is not { } target)
                Report(file, link, $"there is no page at {url}");
            else if (!published.Contains(target))
                Report(file, link, $"{target.Name} is a draft, because Index.md does not list it");
            else if (section is null)
                link.Url = target.Address;
            else if (!target.Ids.Contains(section))
                Report(file, link, $"{target.Name} has nothing called #{section}");
            else if (target != _content.Home)
                link.Url = $"{target.Address}#{section}";
            else if (_contents.Subjects.Any(subject => subject.Address == $"/{section}/"))
                link.Url = $"/{section}/";
            else
                Report(file, link, $"#{section} has no page, because Index.md lists no lesson under it");
        }
    }

    private static bool IsOutside(string url) =>
        Uri.TryCreate(url, UriKind.Absolute, out var address) && address.Scheme is "https" or "http" or "mailto";

    /// <summary>Learn/Dice.md and Dice.md would both become /dice/. A subject called Dice would as well.</summary>
    private void CheckAddresses(IEnumerable<MarkdownFile> published)
    {
        var taken = _contents.Subjects.Select(subject => subject.Address).ToHashSet();
        taken.UnionWith([LearnPage.Address, SearchPage.Address, GettingStartedPage.Address, PrivacyPage.Address]);
        bool IsTaken(string address) => taken.Contains(address)
            || address.StartsWith(LibraryPage.Address)
            || address.StartsWith(GuidesPage.Address);

        foreach (var file in published.Where(file => IsTaken(file.Address)))
        {
            Report(file, file.Document, $"a page of the site already has the address {file.Address}");
        }

        foreach (var files in published.GroupBy(file => file.Address))
        {
            foreach (var second in files.Skip(1))
            {
                Report(second, second.Document, $"{files.First().Name} already has the address {files.Key}");
            }
        }
    }

    private void Report(MarkdownFile file, MarkdownObject place, string message) =>
        _mistakes.Add(new Mistake(file.Name, place.Line + 1, message));
}
