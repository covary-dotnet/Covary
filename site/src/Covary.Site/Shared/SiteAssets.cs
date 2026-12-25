using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.RegularExpressions;

namespace Covary.Site.Shared;

/// <summary>The files that a browser gets beside the pages: style sheets, scripts, fonts and drawings.</summary>
public static class SiteAssets
{
    private static readonly string Folder = Path.Combine(AppContext.BaseDirectory, "assets");

    /// <summary>What opens the lists of the tree, for inside a page.</summary>
    public static readonly string TreeScript = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "tree.js"));

    public static bool HasDrawing(string name) => File.Exists(Path.Combine(Folder, "drawings", $"{name}.svg"));

    public static void CopyTo(string output)
    {
        foreach (var file in Directory.EnumerateFiles(Folder, "*", SearchOption.AllDirectories))
        {
            var copy = Path.Combine(output, Path.GetRelativePath(Folder, file));
            Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
            File.Copy(file, copy, overwrite: true);
        }
    }

    /// <summary>Runs a script of this project, which adds files to the output. False if it fails.</summary>
    public static bool Run(string script, string output)
    {
        using var build = Process.Start("sh", [$"site/src/Covary.Site/{script}", output]);
        build.WaitForExit();

        return build.ExitCode == 0;
    }

    /// <summary>
    /// Writes /site.css as /site.css?v=1a2b3c4d, and every other style sheet and script too. The version changes with
    /// the file, so a browser does not use an old file that it kept with a new page.
    /// </summary>
    /// <param name="output">The folder of the site, where these files are already.</param>
    public static string AddVersions(string html, string output) => Regex.Replace(
        html,
        """(?<=<(link|script) [^>]*(href|src)=")/[^"]+\.(css|js)(?=")""", // in a tag, and not in the text of a page
        link => $"{link.Value}?v={HashOf(Path.Combine(output, link.Value[1..]))}");

    private static string HashOf(string file) =>
        Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file)))[..8];
}
