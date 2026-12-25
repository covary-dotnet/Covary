using System.Net;
using System.Text.RegularExpressions;
using Covary.Site.Docs.Library;
using Covary.Site.Shared.Maths;

namespace Covary.Site.Shared;

/// <summary>What every page of a build can ask for.</summary>
public sealed partial record SiteSetup(bool HasLessons, IReadOnlyList<LibraryPackage> Library, EquationWriter Equations)
{
    /// <summary>Where the site is. An address such as /library/ comes after it.</summary>
    public const string Home = "https://covary.org";

    /// <summary>Where the code of Covary is.</summary>
    public const string Repository = "https://github.com/covary-dotnet/Covary";

    /// <summary>
    /// The HTML of a comment, with its equations written. They are TeX between dollars, as in a lesson, and a dollar
    /// inside code stays a dollar.
    /// </summary>
    /// <exception cref="InvalidOperationException">KaTeX cannot read an equation.</exception>
    public string WriteMaths(string html) => CodeOrEquation().Replace(html, match =>
    {
        if (!match.Groups["tex"].Success) return match.Value;

        var tex = WebUtility.HtmlDecode(match.Groups["tex"].Value);
        try
        {
            return Equations.Write(tex, onItsOwn: false);
        }
        catch (EquationException problem)
        {
            throw new InvalidOperationException($"A comment in src has ${tex}$: {problem.Message}", problem);
        }
    });

    /// <summary>
    /// The same as words alone, for the search and for a search engine: \sqrt{2\pi} is sqrt(2 pi).
    /// </summary>
    public static string ToText(string text) => Equation().Replace(text, match =>
    {
        var tex = match.Groups["tex"].Value
            .Replace(@"\begin{pmatrix} ", "[").Replace(@" \end{pmatrix}", "]").Replace(" &", ",").Replace(@" \\", ";")
            .Replace(@"\dots", "...").Replace(@"\leftarrow", "=").Replace(@"\infty", "infinity")
            .Replace(@"\le ", "<= ").Replace(@"\ge ", ">= ").Replace(@"\approx", "=").Replace(@"\sim", "~")
            .Replace(@"\mid", "|").Replace(@"\lVert ", "|").Replace(@" \rVert", "|").Replace(@"\times", "x")
            .Replace(@"\cdot", "*").Replace(@"\,", " ");
        tex = Mean().Replace(tex, "$1bar");
        tex = Styling().Replace(tex, "$1");
        tex = Fraction().Replace(tex, "{$1}/{$2}");
        tex = Regex.Replace(tex, @"\\binom\{([^{}]*)\}\{([^{}]*)\}", "($1 choose $2)");
        tex = Regex.Replace(tex, @"\\sqrt\{(\w)\}", "sqrt($1)");

        // from the inside out, {k} becomes k, and {n-k} becomes (n-k)
        while (Group().IsMatch(tex))
        {
            tex = Group().Replace(tex, group => group.Length == 3 ? group.Value[1..^1] : $"({group.Value[1..^1]})");
        }

        return Regex.Replace(Regex.Replace(tex, @"(?<=[^\W_])\\", " ").Replace(@"\", ""), " +", " ").Trim();
    });

    [GeneratedRegex(@"\$(?<tex>[^$]+)\$")]
    private static partial Regex Equation();

    [GeneratedRegex(@"\\t?frac\{([^{}]*(?:\{[^{}]*\})?)\}\{([^{}]*(?:\{[^{}]*\})?)\}")]
    private static partial Regex Fraction();

    // the bar of a mean has to stay, as x - x would be 0
    [GeneratedRegex(@"\\bar\{(\w)\}")]
    private static partial Regex Mean();

    // commands that only change how a letter looks
    [GeneratedRegex(@"\\(?:mathrm|mathcal|mathbf|mathit|overline)\{([^{}]*)\}")]
    private static partial Regex Styling();

    [GeneratedRegex(@"\{([^{}]*)\}")]
    private static partial Regex Group();

    [GeneratedRegex(@"<(pre|code)\b[^>]*>.*?</\1>|\$(?<tex>[^$<]+)\$", RegexOptions.Singleline)]
    private static partial Regex CodeOrEquation();
}
