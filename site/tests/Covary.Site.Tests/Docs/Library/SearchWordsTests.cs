using Covary.Site.Docs.Library;

namespace Covary.Site.Tests.Docs.Library;

public class SearchWordsTests
{
    private static readonly LibraryType[] Types = [.. TestSite.Library.SelectMany(package => package.Types)];

    [Fact]
    public void Titles_WhenATypeIsRenamed_StillNameATypeOfTheLibrary()
    {
        var names = Types.Select(type => type.Name.Split('<')[0]).ToHashSet();

        Assert.All(SearchWords.Titles.Keys, name => Assert.Contains(name, names));
    }

    [Fact]
    public void TitleOf_ForEveryType_IsDifferent()
    {
        var titles = Types.Select(SearchWords.TitleOf).ToList();

        Assert.Contains("Cholesky decomposition", titles);
        Assert.Contains("CsvRow", titles); // it is not in titles.txt
        Assert.Equal(titles.Count, titles.Distinct().Count());
    }

    [Theory]
    [InlineData("A short one.", "A short one. For C# and .NET.")]
    [InlineData("", "")]
    public void DescriptionOf_WhenTheSummaryFits_SaysAllOfIt(string summary, string expected) =>
        Assert.Equal(expected, Describe(summary));

    [Fact]
    public void DescriptionOf_WhenTheSummaryIsTooLong_KeepsWholeSentences()
    {
        var first = $"One {string.Concat(Enumerable.Repeat("word ", 15))}more.";

        Assert.Equal($"{first} For C# and .NET.", Describe($"{first} {first}"));
    }

    [Fact]
    public void DescriptionOf_WhenTheFirstSentenceIsTooLong_EndsAfterAWord()
    {
        var description = Describe(string.Concat(Enumerable.Repeat("word ", 60)) + "end.");

        Assert.EndsWith("word... For C# and .NET.", description);
        Assert.InRange(description.Length, 140, 155);
    }

    [Fact]
    public void DescriptionOf_WhenTheCutWouldBeInsideAFormula_StopsBeforeIt()
    {
        const string start = "The number of heads in many flips of a coin that is not fair";

        Assert.Equal(
            $"{start}... For C# and .NET.",
            Describe($"{start}, with the probability (n choose k, or its log) p^k (1 - p, to the power of the rest)."));
    }

    [Fact]
    public void DescriptionOf_ForEveryType_FitsInASearchResult() =>
        Assert.All(Types, type => Assert.InRange(SearchWords.DescriptionOf(type).Length, 20, 155));

    [Fact]
    public void Build_ForAType_PutsTheWordsInItsHeadAndKeepsItsNameOnThePage()
    {
        var site = TestSite.Build([("Index.md", "# Learn maths")], TestSite.Library);

        var page = TestSite.ReadPage(site, "/library/numerics/linear-algebra/cholesky/");
        Assert.Contains("<title>Cholesky decomposition: Covary</title>", page);
        Assert.Contains("<meta property=\"og:title\" content=\"Cholesky decomposition\">", page);
        Assert.Contains("href=\"/library/numerics/linear-algebra/cholesky/index.md\"", page);
        Assert.Matches("<h1>.*Cholesky.*T.*</h1>", page);

        Assert.DoesNotContain("text/markdown", TestSite.ReadPage(site, "/privacy/"));
    }

    private static string Describe(string summary) => SearchWords.DescriptionOf(
        Types[0] with { Comment = Types[0].Comment with { Description = summary } });
}
