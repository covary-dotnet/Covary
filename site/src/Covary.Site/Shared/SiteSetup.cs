using Covary.Site.Docs.Library;
using Covary.Site.Shared.Maths;

namespace Covary.Site.Shared;

/// <summary>What every page of a build can ask for.</summary>
public sealed record SiteSetup(bool HasLessons, IReadOnlyList<LibraryPackage> Library, EquationWriter Equations)
{
    /// <summary>Where the site is. An address such as /library/ comes after it.</summary>
    public const string Home = "https://covary.org";

    /// <summary>Where the code of Covary is.</summary>
    public const string Repository = "https://github.com/covary-dotnet/Covary";

    /// <summary>The HTML of a comment, with its equations written.</summary>
    public string WriteMaths(string html) => CommentMaths.ToHtml(html, Equations);
}
