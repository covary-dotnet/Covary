using System.Text.RegularExpressions;
using Covary.Site.Pages;

namespace Covary.Site.Tests;

public class AccuracyTests
{
    private static readonly AccuracyPage.AccuracyCheck[] Checks = AccuracyPage.Checks;

    [Fact]
    public void Checks_AreAboutAreasOfTheLibraryAndHaveNumbersThatCanBeTrue()
    {
        var areas = AccuracyPage.ReadAreas(TestSite.Library).Select(area => area.Name).ToList();

        Assert.All(Checks, check =>
        {
            Assert.Contains(check.Area, areas);
            Assert.StartsWith("https://", check.Url);
            Assert.InRange(check.Cases, 2, int.MaxValue);
            Assert.InRange(check.Worst, 0, check.Typical);
            Assert.InRange(check.Typical, check.Worst, 16);
            Assert.InRange(check.Limit ?? check.Worst, check.Worst, 16);
        });
        Assert.Equal(Checks.Length, Checks.DistinctBy(check => (check.Area, check.What, check.From)).Count());
    }

    [Fact]
    public void Build_WithDrafts_ShowsEveryCheckWithTheWeakestOfAnAreaFirst()
    {
        var site = Build(withDrafts: true);
        var page = TestSite.ReadPage(site, AccuracyPage.Address);

        foreach (var area in Checks.GroupBy(check => check.Area))
        {
            var rows = area.OrderBy(check => check.Worst).Select(check =>
                $"<strong>{AccuracyDigits.Format(check.Worst)}</strong>digits.*" +
                $"in the worst of {check.Cases:N0} cases.*" +
                $"{AccuracyDigits.Format(check.Typical)} digits in a typical case");

            Assert.Matches($"{area.Key}</a></h3>.*{string.Join(".*", rows)}", page);
        }

        // a check that loses digits is named again among the weak points
        Assert.Equal(
            Checks.Count(check => check.Limit > check.Worst),
            Regex.Count(page, "Covary loses digits here:"));
        Assert.Contains(AccuracyPage.Address, site.Drafts);
        Assert.Contains($"href=\"{AccuracyPage.Address}\"", site.Pages["/library/"]);
    }

    [Fact]
    public void Build_WithoutDrafts_LeavesOutTheDraftAndItsLink()
    {
        var site = Build(withDrafts: false);

        Assert.Equal(AccuracyPage.IsDraft, site.Drafts.Contains(AccuracyPage.Address));
        Assert.Equal(!AccuracyPage.IsDraft, site.Pages.ContainsKey(AccuracyPage.Address));
        Assert.Equal(!AccuracyPage.IsDraft, site.Pages["/library/"].Contains(AccuracyPage.Address));
    }

    [Theory]
    [InlineData(14.28, "14.2")]
    [InlineData(8.09, "8.0")]
    [InlineData(16, "16.0")]
    public void Format_WhenThereAreMoreDecimals_RoundsDown(decimal digits, string expected) =>
        Assert.Equal(expected, AccuracyDigits.Format(digits));

    [Fact]
    public void Page_WhenItExplainsDigits_HasTheRightNumbers()
    {
        var page = TestSite.ReadPage(Build(withDrafts: true), AccuracyPage.Address);

        Assert.Contains("<samp>0.09999999997671694</samp>", page);
        Assert.Equal(9.6, CountDigits(1000000.1 - 1000000, 0.1), 0.05);
        Assert.Contains("only 9.6 digits agree", page);

        Assert.Equal(3.395, CountDigits(22.0 / 7, Math.PI), 0.001);
        Assert.Contains("That is about 3.4 digits", page);
        Assert.Equal(2484, Math.PI / (22.0 / 7 - Math.PI), 0.5);
        Assert.Contains("one part in 2,484", page);

        static double CountDigits(double ours, double reference) =>
            -Math.Log10(Math.Abs(ours - reference) / Math.Abs(reference));
    }

    private static SiteResult Build(bool withDrafts)
    {
        (string, string)[] files = [("Index.md", "# Learn maths")];
        var content = new ContentFolder([new MarkdownFile("Index.md", "# Learn maths")]);

        return SiteBuilder.Build(content, TestSite.Compile(files), TestSite.Library, withDrafts);
    }
}
