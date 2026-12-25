using System.Net;
using System.Text.RegularExpressions;
using Covary.Site.Build;
using Covary.Site.Docs;
using Covary.Site.Docs.Library;
using Covary.Site.Shared.Code;

namespace Covary.Site.Tests.Docs.Library;

// RunExamples.cs runs the examples themselves
public class FSharpExamplesTests
{
    private static readonly SiteResult Site =
        TestSite.Build([("Index.md", "# Learn maths")], TestSite.Library);

    [Fact]
    public void All_ForTheLibrary_HasEachExampleAndNoOther()
    {
        var types = TestSite.Library.SelectMany(package => package.Types).ToList();
        var ofTypes = types.Where(type => type.Comment.Example != "").Select(type => type.Name.Split('<')[0]);
        var ofMembers = types.SelectMany(type => type.Groups
            .SelectMany(group => group.Members)
            .Where(member => member.Comment.Example != "")
            .Select(member => FSharpExamples.NameOf(type.Name, member)));

        Assert.Equal(
            TestSite.Library.Select(package => package.Name).Concat(ofTypes).Concat(ofMembers).Distinct().Order(),
            FSharpExamples.All.Keys.Order());
        Assert.DoesNotContain(FSharpExamples.All.Values, code => code.Contains("// -----"));
    }

    [Theory]
    [InlineData("/library/plots/")]
    [InlineData("/library/numerics/calculus/integral/")]
    [InlineData("/library/numerics/special-functions/elliptic-function/")]
    public void Build_WhenAPageHasAnExample_ShowsItInBothLanguages(string address)
    {
        var page = TestSite.ReadPage(Site, address);

        Assert.Contains("data-both", page);
        Assert.Contains("<button type=\"button\" data-show=\"fsharp\">F#</button>", page);
        Assert.Contains("<pre data-language=\"csharp\">", page);
        Assert.Contains("<pre data-language=\"fsharp\">", page);
    }

    [Fact]
    public void Build_WhenAnExampleHasLines_KeepsItsText()
    {
        var html = Site.Pages["/getting-started/"];
        var code = Regex.Match(html, "<pre data-language=\"fsharp\".*?</pre>", RegexOptions.Singleline).Value;

        Assert.Equal(
            FSharpExamples.Find("Covary.Numerics"),
            WebUtility.HtmlDecode(Regex.Replace(code, "<[^>]*>", "")));
    }

    [Fact]
    public void Write_ForAProgram_HasTheExampleInFSharpToo()
    {
        var pages = TextPages.Write(TestSite.Library, TestSite.Accuracy);

        Assert.Contains($"```fsharp\n{FSharpExamples.Find("Covary.Data")}\n```", pages["/library/data/index.md"]);
        Assert.Contains(
            $"```fsharp\n{FSharpExamples.Find("Nuts.Sample")}\n```",
            pages["/library/numerics/sampling/nuts/index.md"]);
    }

    [Theory]
    [InlineData("let x = 1.5 // a let", "let:text-keyword 1.5:text-literal // a let:text-quiet")]
    [InlineData("open Covary.Plots", "open:text-keyword")]
    [InlineData("Plot(Title = \"in\")", "Plot:text-type \"in\":text-literal")]
    [InlineData("$\"{a.B:F2} m\"", "$\"{:text-literal :F2} m\":text-literal")]
    public void Split_ForFSharp_ColoursTheWords(string code, string expected)
    {
        var parts = FSharpColors.Split(code).ToList();

        Assert.Equal(code, string.Concat(parts.Select(part => part.Text)));
        Assert.Equal(
            expected,
            string.Join(' ', parts.Where(part => part.Color != "").Select(part => $"{part.Text}:{part.Color}")));
    }
}
