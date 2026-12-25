using Covary.Site.Shared;

namespace Covary.Site.Tests.Shared;

public class SiteAssetsTests
{
    [Fact]
    public void AddVersions_WhenAStyleSheetChanges_ChangesItsAddress()
    {
        const string Page = """<link rel="stylesheet" href="/site.css"><script src="/search.js" defer></script>""";
        var folder = Directory.CreateTempSubdirectory().FullName;
        File.WriteAllText(Path.Combine(folder, "search.js"), "search();");

        File.WriteAllText(Path.Combine(folder, "site.css"), "p { color: navy }");
        var before = SiteAssets.AddVersions(Page, folder);
        File.WriteAllText(Path.Combine(folder, "site.css"), "p { color: black }");
        var after = SiteAssets.AddVersions(Page, folder);

        Directory.Delete(folder, recursive: true);
        Assert.Matches("""href="/site.css\?v=[0-9a-f]{8}".*src="/search.js\?v=[0-9a-f]{8}" defer>""", before);
        Assert.NotEqual(before, after);
    }

    [Fact]
    public void AddVersions_WhenTheTextNamesAScript_LeavesItAsItIs()
    {
        const string Page = """<p>Write src="/x.js" in a page.</p>""";

        Assert.Equal(Page, SiteAssets.AddVersions(Page, "no folder"));
    }
}
