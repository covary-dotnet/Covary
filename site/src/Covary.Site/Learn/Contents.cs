using System.Text.RegularExpressions;
using Covary.Site.Docs;
using Covary.Site.Docs.Guides;
using Covary.Site.Docs.Library;
using Covary.Site.Search;
using Covary.Site.Shared.Pages;
using Covary.Site.Shared.Prose;
using Markdig.Renderers.Html;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace Covary.Site.Learn;

/// <param name="Address">Its page, such as /probability/.</param>
public sealed record Subject(string Name, string Address)
{
    /// <summary>What Index.md says about it.</summary>
    public List<ParagraphBlock> Opening { get; } = [];

    public List<ContentsEntry> Lessons { get; } = [];
}

/// <param name="Needs">What to read first.</param>
public sealed record ContentsEntry(
    Subject Subject,
    MarkdownFile Lesson,
    string Summary,
    IReadOnlyList<MarkdownFile> Needs);

/// <summary>
/// The published lessons in reading order, from the lists in Index.md. Each ## heading is a subject. In each item, the
/// first link is the lesson, the words after it are its summary, and any other link is something to read first.
/// </summary>
public sealed class Contents
{
    private readonly ContentFolder _content;
    private readonly List<Subject> _subjects = [];
    private readonly List<Mistake> _mistakes = [];

    /// <summary>The words under the title.</summary>
    public List<ParagraphBlock> Opening { get; } = [];

    /// <summary>The subjects that have a lesson.</summary>
    public IEnumerable<Subject> Subjects => _subjects.Where(subject => subject.Lessons.Count > 0);

    /// <summary>The headings of Index.md with no lesson under them, which the site does not show.</summary>
    public IEnumerable<Subject> EmptySubjects => _subjects.Where(subject => subject.Lessons.Count == 0);

    public IReadOnlyList<Mistake> Mistakes => _mistakes;

    private IEnumerable<ContentsEntry> Entries => _subjects.SelectMany(subject => subject.Lessons);

    public Contents(ContentFolder content)
    {
        _content = content;

        foreach (var equation in content.Home.Equations)
        {
            Report(equation, "lists show these words without formatting, so use no equation here");
        }

        foreach (var block in content.Home.Document)
        {
            switch (block)
            {
                case HeadingBlock { Level: 2 } heading:
                    ReadSubject(heading);
                    break;
                case ParagraphBlock words:
                    (_subjects.LastOrDefault()?.Opening ?? Opening).Add(words);
                    break;
                case ListBlock list:
                    ReadList(list);
                    break;
                default:
                    Report(block, "only ## subjects, sentences and lists of lessons go in this file");
                    break;
            }
        }
    }

    public ContentsEntry? Find(MarkdownFile lesson) => Entries.FirstOrDefault(entry => entry.Lesson == lesson);

    public ContentsEntry? Before(ContentsEntry entry) => Entries.TakeWhile(other => other != entry).LastOrDefault();

    public ContentsEntry? After(ContentsEntry entry) =>
        Entries.SkipWhile(other => other != entry).ElementAtOrDefault(1);

    private void ReadSubject(HeadingBlock heading)
    {
        var id = heading.GetAttributes().Id!;
        var address = $"/{id}/";

        // the address is also a folder on the disk, and ../ would lead out of the site
        if (!Regex.IsMatch(id, "^[A-Za-z0-9-]+$"))
            Report(heading, $"{address} cannot be an address. Use letters, digits and -, as in {{#linear-algebra}}");
        if (address is LearnPage.Address or LibraryPage.Address or SearchPage.Address
            or GettingStartedPage.Address or GuidesPage.Address or PrivacyPage.Address)
            Report(heading, $"a page of the site already has the address {address}");

        _subjects.Add(new Subject(MarkdownFile.TextOf(heading.Inline!), address));
    }

    private void ReadList(ListBlock list)
    {
        if (_subjects.Count == 0)
        {
            Report(list, "put a ## subject above this list");
            _subjects.Add(new Subject("", ""));
        }

        foreach (var item in list)
        {
            ReadItem(item, _subjects[^1]);
        }
    }

    private void ReadItem(Block item, Subject subject)
    {
        var links = item.Descendants<LinkInline>().ToList();
        if (links.Count == 0)
        {
            Report(item, "start with a link to the lesson");
            return;
        }

        // a link to a file that does not exist is reported with the other links of the page
        if (FileAt(links[0]) is not { } lesson) return;

        var needs = links.Skip(1).Select(FileAt).OfType<MarkdownFile>().ToList();

        if (Find(lesson) is not null) Report(item, $"{lesson.Name} is already in the list");
        foreach (var needed in needs.Where(needed => Find(needed) is null))
        {
            Report(item, $"{lesson.Name} needs {needed.Name}, so list that one first");
        }

        subject.Lessons.Add(new ContentsEntry(subject, lesson, ReadSummary(links[0]), needs));
    }

    private string ReadSummary(LinkInline lesson)
    {
        var words = lesson.Parent!
            .SkipWhile(inline => inline != lesson)
            .Skip(1)
            .TakeWhile(inline => inline is not LinkInline)
            .Select(MarkdownFile.TextOf);

        var parts = string.Concat(words).Split(" Needs ");

        // words between Needs and a link would be in neither the summary nor the list of what to read first
        if (parts.Skip(1).Any(part => !string.IsNullOrWhiteSpace(part)))
            Report(lesson, "the summary ends at Needs, so a link must follow it");

        return parts[0].Trim();
    }

    private MarkdownFile? FileAt(LinkInline link) => _content.Follow(_content.Home, link.Url ?? "");

    private void Report(MarkdownObject place, string message) =>
        _mistakes.Add(new Mistake(_content.Home.Name, place.Line + 1, message));
}
