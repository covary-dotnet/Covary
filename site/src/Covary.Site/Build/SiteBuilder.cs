using Covary.Lessons;
using Covary.Site.Docs;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Search;
using Covary.Site.Shared;
using Covary.Site.Shared.Maths;
using Covary.Site.Shared.Pages;
using Covary.Site.Shared.Prose;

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

        var lessons = new LessonBuilder(_content, _contents, _createLesson, _equations, _writer);
        foreach (var file in published)
        {
            _mistakes.AddRange(file.Mistakes);
            if (!withDrafts) _mistakes.AddRange(file.FindPlaceholders());

            lessons.Prepare(file, published);
        }
        _mistakes.AddRange(lessons.Mistakes);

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
            [Addresses.Search] = _writer.Write<SearchPage>(
                (nameof(SearchPage.Library), _library),
                (nameof(SearchPage.Index), SearchIndex.Write(lessons, _contents, _library)),
                (nameof(Contents), _contents)),
            [Addresses.NotFound] = _writer.Write<NotFoundPage>(),
            [Addresses.Privacy] = _writer.Write<PrivacyPage>(),
        };

        if (_withLessons) LearnPages.Write(pages, _writer, _content.Home, _contents, _equations, lessons);
        else pages.Add(_content.Home.Address, _writer.Write<FrontPage>((nameof(FrontPage.Library), _library)));

        DocsPages.Write(pages, _writer, _library, _accuracy);
        return pages;
    }

    /// <summary>Learn/Dice.md and Dice.md would both become /dice/. A subject called Dice would as well.</summary>
    private void CheckAddresses(IEnumerable<MarkdownFile> published)
    {
        var subjects = _contents.Subjects.Select(subject => subject.Address).ToHashSet();
        bool IsTaken(string address) => subjects.Contains(address) || Addresses.IsTaken(address);

        foreach (var file in published.Where(file => IsTaken(file.Address)))
        {
            Report(file, $"a page of the site already has the address {file.Address}");
        }

        foreach (var files in published.GroupBy(file => file.Address))
        {
            foreach (var second in files.Skip(1))
            {
                Report(second, $"{files.First().Name} already has the address {files.Key}");
            }
        }
    }

    private void Report(MarkdownFile file, string message) => _mistakes.Add(new Mistake(file.Name, 1, message));
}
