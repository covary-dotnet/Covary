using Covary.Site.Shared.Prose;

namespace Covary.Site.Learn;

/// <summary>The Markdown files of the content folder.</summary>
public sealed class ContentFolder(IEnumerable<MarkdownFile> files)
{
    public const string HomeName = "Index.md";

    private readonly Dictionary<string, MarkdownFile> _files = files.ToDictionary(file => file.Name);

    public MarkdownFile Home => _files[HomeName];

    public IEnumerable<MarkdownFile> Files => _files.Values;

    public static ContentFolder Read(string folder) =>
        new(ReadFiles(folder, "*.md").Select(file => new MarkdownFile(file.Name, file.Text)));

    /// <summary>The path of each file inside the folder, such as Learn/Numbers/Counting.md, and what it says.</summary>
    public static IReadOnlyList<(string Name, string Text)> ReadFiles(string folder, string pattern) =>
    [
        .. Directory.EnumerateFiles(folder, pattern, SearchOption.AllDirectories)
            .Select(path => (Path.GetRelativePath(folder, path).Replace('\\', '/'), File.ReadAllText(path))),
    ];

    /// <summary>The file that a link such as ../Numbers/Counting.md#zero leads to, or null if there is none.</summary>
    public MarkdownFile? Follow(MarkdownFile from, string link)
    {
        // Uri knows how to follow .. and #, once the folder has an address of its own
        var isAddress = Uri.TryCreate(new Uri($"content:///{from.Name}"), link, out var target);
        if (!isAddress || target!.Scheme != "content") return null;

        return _files.GetValueOrDefault(target.AbsolutePath[1..]);
    }
}
