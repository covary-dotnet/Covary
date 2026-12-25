using System.Net;
using System.Text.Json;
using System.Text.RegularExpressions;
using Covary.Site.Docs.Guides;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;
using Covary.Site.Shared.Prose;

namespace Covary.Site.Search;

/// <summary>What the search page knows about one lesson, type or member.</summary>
/// <param name="Name">Such as Binomial distribution, Binomial or Binomial.Probability.</param>
/// <param name="Place">The subject of a lesson, or the package and area of a type.</param>
/// <param name="Summary">What a result shows under the name.</param>
/// <param name="Text">Everything else that a search looks through.</param>
/// <param name="IsProperty">Whether it is a value that a type has, and not a type or a method.</param>
public sealed record SearchEntry(
    string Name,
    string Place,
    string Address,
    string Summary,
    string Text,
    bool IsProperty = false);

/// <summary>Writes the entries for search.js, from the lessons and the comments of the library.</summary>
internal static class SearchIndex
{
    public static string Write(
        IEnumerable<MarkdownFile> lessons,
        Contents contents,
        IEnumerable<LibraryPackage> library)
    {
        var entries = new
        {
            Lessons = Guide.All.Select(ReadGuide)
                .Concat(lessons.Select(lesson => ReadLesson(lesson, contents.Find(lesson)))),
            Library = library
                .SelectMany(package => package.Areas)
                .SelectMany(area => area.Types.SelectMany(type => ReadType(type, area))),
        };

        return JsonSerializer.Serialize(entries, JsonSerializerOptions.Web);
    }

    /// <summary>By its headings and not its text, which would put it before each type that it uses.</summary>
    private static SearchEntry ReadGuide(Guide guide) => new(
        guide.Title,
        "Guide",
        guide.Address,
        guide.Opening,
        string.Join(". ", guide.File.Sections.Select(section => section.Title)));

    private static SearchEntry ReadLesson(MarkdownFile lesson, ContentsEntry? entry) =>
        new(lesson.Title, entry?.Subject.Name ?? "", lesson.Address, entry?.Summary ?? "", lesson.Text);

    /// <summary>The type, and then each of its names once. What has no name, such as +, is part of the type.</summary>
    private static IEnumerable<SearchEntry> ReadType(LibraryType type, LibraryArea area)
    {
        var place = area.Name == "" ? type.Package : $"{type.Package}, {area.Title}";
        var members = type.Groups
            .SelectMany(group => group.Members)
            .ToLookup(member => char.IsUpper(member.Id[0]) ? member.Id.Split('-')[0] : "");

        yield return ReadComments(type.Name, place, type.Address, [type.Comment, .. members[""].Select(CommentOf)]);

        foreach (var overloads in members.Where(overloads => overloads.Key != ""))
        {
            var entry = ReadComments(
                $"{type.Name.Split('<')[0]}.{overloads.Key}",
                place,
                $"{type.Address}#{overloads.Key}",
                [.. overloads.Select(CommentOf)]);

            yield return entry with { IsProperty = overloads.All(IsProperty) };
        }
    }

    private static LibraryComment CommentOf(LibraryMember member) => member.Comment;

    /// <summary>Or a value of an enum.</summary>
    private static bool IsProperty(LibraryMember member) => member.Signature.All(part => part.Text != "(");

    private static SearchEntry ReadComments(string name, string place, string address, LibraryComment[] comments)
    {
        var texts = comments.SelectMany(TextsOf).Skip(1).Where(text => text != "");
        return new SearchEntry(name, place, address, comments[0].Description, string.Join(" ", texts));
    }

    /// <summary>The words of a comment, with its summary first.</summary>
    private static IEnumerable<string> TextsOf(LibraryComment comment) =>
    [
        comment.Description,
        .. new[] { comment.Remarks, comment.Returns }
            .Concat(comment.Parameters.Select(parameter => $"{parameter.Name}: {parameter.Text}"))
            .Concat(comment.Exceptions.Select(exception => exception.Text))
            .Select(html => SiteSetup.ToText(WebUtility.HtmlDecode(Regex.Replace(html, @"<[^>]*>|\s+", " ")))),
    ];
}
