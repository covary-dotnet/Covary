namespace Covary.Site.Shared;

/// <summary>
/// The addresses of the pages that are always there. A lesson, a subject and a type have theirs from their names.
/// </summary>
public static class Addresses
{
    public const string Learn = "/learn/";
    public const string GettingStarted = "/getting-started/";
    public const string Guide = "/guide/";
    public const string Library = "/library/";
    public const string Accuracy = "/library/accuracy/";
    public const string Search = "/search/";
    public const string Privacy = "/privacy/";

    /// <summary>Cloudflare Pages looks for a file with this name.</summary>
    public const string NotFound = "/404.html";

    /// <summary>The start of a breadcrumb, and an entry of the menu.</summary>
    public static readonly (string Name, string Address) LearnStep = ("Learn", Learn);

    /// <inheritdoc cref="LearnStep" />
    public static readonly (string Name, string Address) LibraryStep = ("Library", Library);

    /// <summary>The start of a breadcrumb.</summary>
    public static readonly (string Name, string Address) GuideStep = ("Guide", Guide);

    /// <summary>Whether it is a page of the docs, which have the tree of the library beside them.</summary>
    public static bool IsDocs(string address) =>
        address == GettingStarted || address.StartsWith(Guide) || address.StartsWith(Library);

    /// <summary>Whether a lesson or a subject cannot have it, because another page has it or is above it.</summary>
    public static bool IsTaken(string address) => address is Learn or Search or Privacy || IsDocs(address);

    /// <summary>The page as Markdown, such as /library/data/index.md for /library/data/.</summary>
    public static string TextOf(string page) => $"{page}index.md";
}
