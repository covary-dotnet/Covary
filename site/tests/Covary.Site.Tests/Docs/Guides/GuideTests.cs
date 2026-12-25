using System.Text.RegularExpressions;
using Covary.Site.Build;
using Covary.Site.Docs;
using Covary.Site.Docs.Guides;

namespace Covary.Site.Tests.Docs.Guides;

// RunExamples.cs runs the programs of the guide
public class GuideTests
{
    private static readonly SiteResult Site =
        TestSite.Build([("Index.md", "# Learn maths")], TestSite.Library);

    public static TheoryData<string> Names => [.. Guide.All.Select(guide => guide.Name)];

    [Fact]
    public void All_ForTheFolder_HasEachFile() => Assert.Equal(
        Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "guide"), "*.md")
            .Select(Path.GetFileNameWithoutExtension)
            .Order(),
        Guide.All.Select(guide => guide.Name).Order());

    [Theory]
    [MemberData(nameof(Names))]
    public void Build_ForAGuide_ShowsEachProgramInBothLanguages(string name)
    {
        var guide = Guide.All.Single(guide => guide.Name == name);
        var page = Site.Pages[guide.Address];
        var cSharp = Regex.Count(guide.Text, "(?m)^```csharp$");
        var fSharp = Regex.Count(guide.Text, "(?m)^```fsharp$");

        // only the notes for F# have programs in one language
        Assert.Equal(name == "UseFsharp" ? 0 : fSharp, cSharp);
        Assert.Equal(fSharp, Regex.Count(page, "<div class=\"code-block"));
        Assert.Equal(cSharp, Regex.Count(page, "data-both"));
        Assert.DoesNotContain("```", page);
        Assert.Equal(guide.File.Equations.Count > 0, page.Contains("class=\"katex\""));
        Assert.DoesNotContain("class=\"math\"", page);
    }

    [Fact]
    public void Build_ForAGuide_LeadsToItsNeighboursInTheMenu()
    {
        var page = TestSite.ReadPage(Site, Guide.All[1].Address);

        Assert.Contains($"<a rel=\"prev\" href=\"{Guide.All[0].Address}\">", page);
        Assert.Contains($"rel=\"next\" href=\"{Guide.All[2].Address}\">", page);
    }

    [Fact]
    public void Write_ForAGuide_HasItsTextWithWholeAddresses()
    {
        var pages = TextPages.Write(TestSite.Library, TestSite.Accuracy);

        Assert.Contains("](https://covary.org/guide/line.svg)", pages["/guide/fit-data/index.md"]);
        Assert.Contains("](https://covary.org/guide/fit-data/index.md)", pages["/guide/solve-equations/index.md"]);
        Assert.Contains("https://covary.org/guide/fit-data/index.md", pages["/llms.txt"]);
    }
}
