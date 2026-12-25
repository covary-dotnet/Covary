using System.Text.RegularExpressions;

namespace Covary.Site.Docs.Library;

/// <summary>
/// What a browser tab and a search engine say about the page of a type, in words that somebody would search for.
/// </summary>
public static class SearchWords
{
    // a search engine cuts off much more than this
    private const int LongestDescription = 155;

    private const int ShortestDescription = 30;

    private const string Ending = " For C# and .NET.";

    /// <summary>Cholesky decomposition for Cholesky, from titles.txt.</summary>
    public static readonly IReadOnlyDictionary<string, string> Titles = File
        .ReadLines(Path.Combine(AppContext.BaseDirectory, "titles.txt"))
        .Where(line => !line.StartsWith('#'))
        .Select(line => line.Split(" = "))
        .ToDictionary(parts => parts[0], parts => parts[1]);

    public static string TitleOf(LibraryType type) => Titles.GetValueOrDefault(type.Name.Split('<')[0], type.Name);

    /// <summary>
    /// As many sentences of the summary as fit. If the first one is too long, it stops at a comma or a colon that is
    /// not inside a formula, and otherwise after a word.
    /// </summary>
    public static string DescriptionOf(LibraryType type)
    {
        var room = LongestDescription - Ending.Length;
        var text = type.Comment.Description;
        if (text == "") return "";
        if (text.Length <= room) return text + Ending;

        var end = Regex.Matches(text, @"\.(?= [A-Z0-9])")
            .Select(stop => stop.Index + 1)
            .LastOrDefault(at => at <= room);
        if (end > 0) return text[..end] + Ending;

        room -= "...".Length;
        var pause = Regex.Matches(text, "[,:;](?= )")
            .Select(stop => stop.Index)
            .LastOrDefault(at => at <= room && text[..at].Count(c => c == '(') == text[..at].Count(c => c == ')'));
        if (pause < ShortestDescription) pause = text.LastIndexOf(' ', room);

        return text[..pause].TrimEnd(',', ':', ';') + "..." + Ending;
    }
}
