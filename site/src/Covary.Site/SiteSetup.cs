using System.Net;
using System.Text.RegularExpressions;

namespace Covary.Site;

/// <summary>What every page of a build can ask for.</summary>
public sealed partial record SiteSetup(bool HasLessons, IReadOnlyList<LibraryPackage> Library, EquationWriter Equations)
{
    /// <summary>
    /// The HTML of a comment, with its equations written. They are TeX between dollars, as in a lesson, and a dollar
    /// inside code stays a dollar.
    /// </summary>
    public string WriteMaths(string html) => CodeOrEquation().Replace(html, match => match.Groups["tex"].Success
        ? Equations.Write(WebUtility.HtmlDecode(match.Groups["tex"].Value), onItsOwn: false)
        : match.Value);

    /// <summary>The same as words alone, for the search and for a search engine.</summary>
    public static string ToText(string text) =>
        text.Replace("$", "").Replace(@"\dots", "...").Replace(@"\,", " ");

    [GeneratedRegex(@"<(pre|code)\b[^>]*>.*?</\1>|\$(?<tex>[^$<]+)\$", RegexOptions.Singleline)]
    private static partial Regex CodeOrEquation();
}
