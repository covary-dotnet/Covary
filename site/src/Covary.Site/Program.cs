using Covary.Lessons;
using Covary.Site.Build;
using Covary.Site.Docs;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;
using Covary.Site.Shared.Prose;

// for now the site is about the library alone, and this shows the lessons too, such as while one is written
var withLessons = args.Contains("--lessons");
args = [.. args.Where(arg => arg != "--lessons")];

// a first word such as --draft is a misspelled option, and not the name of a folder
if (args is not ([] or [_] or [_, "--drafts"]) || args is [['-', ..], ..])
{
    Console.Error.WriteLine("""
        To see the site while you write it: dotnet run --project site/src/Covary.Site
        To build it: dotnet run --project site/src/Covary.Site -- <output folder> [--drafts]
        Add -- --lessons to either, for the lessons too.
        """);
    return 1;
}

// GetFiles gives the name as it is written, and index.md would not do
var files = Directory.Exists("content") ? Directory.GetFiles("content").Select(Path.GetFileName) : [];
if (!files.Contains(MarkdownFile.HomeName))
{
    Console.Error.WriteLine("There is no content/Index.md here. Run this from the top of the repository.");
    return 1;
}

var library = LibraryReader.ReadPackages("src");
AccuracyReport? accuracy = null;
try
{
    accuracy = AccuracyReport.Measure();
}
catch (Exception problem)
{
    // whatever it is, somebody who writes a lesson can go on without this page
    Console.Error.WriteLine(problem.Message);
}

if (args is not [var output, ..])
{
    const string Folder = "site/src/Covary.Site/obj/preview";
    SiteAssets.CopyTo(Folder);
    if (!SiteAssets.Run("build-css.sh", Folder)) return 1;

    try
    {
        await new Preview("content", library, accuracy, Folder, withLessons).Serve(
            "http://127.0.0.1:5188",
            address => Console.WriteLine($"The site is at {address}. " + (withLessons
                ? "Save a lesson, and its page changes. "
                : "Add -- --lessons to see the lessons too. ")
                + "After a change to anything else, start it again"));
        return 0;
    }
    catch (IOException problem)
    {
        // such as an address that another preview uses
        Console.Error.WriteLine(problem.Message);
        return 1;
    }
}

// the site is never published without its accuracy page
if (accuracy is null) return 1;

// a page that this build does not write, such as a draft, would stay and be published
if (File.Exists(Path.Combine(output, "index.html")))
{
    Console.Error.WriteLine($"{output} has a site in it already. Delete it, or name another folder.");
    return 1;
}

var site = SiteBuilder.Build(
    ContentFolder.Read("content"),
    Content.Create,
    library,
    accuracy,
    withDrafts: args.Length > 1,
    withLessons);

foreach (var mistake in site.Mistakes)
{
    Console.Error.WriteLine(mistake);
}
if (site.Mistakes.Count > 0) return 1;

// these come before the pages, because a page names the version of its style sheets and scripts
SiteAssets.CopyTo(output);
if (!SiteAssets.Run("build-css.sh", output)) return 1;
if (withLessons && !SiteAssets.Run("build-browser.sh", output)) return 1;

foreach (var (address, html) in site.Pages)
{
    var file = Path.Combine(output, address.EndsWith('/') ? $"{address[1..]}index.html" : address[1..]);
    Directory.CreateDirectory(Path.GetDirectoryName(file)!);
    File.WriteAllText(file, SiteAssets.AddVersions(html, output));
}

foreach (var (address, text) in TextPages.Write(library, accuracy))
{
    File.WriteAllText(Path.Combine(output, address[1..]), text);
}

// for search engines, which read a list with one address on each line
var listed = site.Pages.Keys.Where(address => address.EndsWith('/') && address != Addresses.Search);
File.WriteAllLines(Path.Combine(output, "sitemap.txt"), listed.Order().Select(address => SiteSetup.Home + address));
File.WriteAllText(Path.Combine(output, "robots.txt"), $"Sitemap: {SiteSetup.Home}/sitemap.txt\n");

Console.WriteLine($"Wrote {site.Pages.Count} pages to {output}");
Console.WriteLine($"The accuracy page, with {accuracy.System} and {accuracy.Runtime}:");
foreach (var check in accuracy.Checks)
{
    var (typical, worst) = (AccuracyCheck.Format(check.Typical), AccuracyCheck.Format(check.Worst.Digits));
    Console.WriteLine($"{typical,6} typical {worst,6} worst  {check.What} ({check.From})");
}
foreach (var address in site.Drafts)
{
    Console.WriteLine($"{address} is a draft, and a build without --drafts leaves it out");
}
foreach (var subject in site.EmptySubjects)
{
    Console.WriteLine($"Index.md lists no lesson under {subject}, so no page shows it");
}
if (!withLessons) Console.WriteLine("The lessons are not in this build. Add --lessons for them");

return 0;
