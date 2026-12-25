namespace Covary.Site.Tests.Learn;

public class ContentsTests
{
    private const string Index = """
        # Learn maths

        ## Numbers

        - [Counting](Learn/Numbers/Counting.md) What a number is for.

        ## Probability & chance

        - [Coin flips](Learn/Probability/CoinFlips.md) Heads or tails.
        - [Coin counts](Learn/Probability/CoinCounts.md) How many *heads*.
          Needs [counting](Learn/Numbers/Counting.md) and [flips](Learn/Probability/CoinFlips.md).
        """;

    private static readonly (string Name, string Text)[] Lessons =
    [
        ("Learn/Numbers/Counting.md", "# Counting"),
        ("Learn/Probability/CoinFlips.md", "# Coin flips"),
        ("Learn/Probability/CoinCounts.md", "# Coin counts"),
    ];

    [Fact]
    public void Build_WhenLessonsAreListed_PlacesEachOneAmongTheOthers()
    {
        var site = TestSite.Build([("Index.md", Index), .. Lessons]);

        Assert.Empty(site.Mistakes);
        Assert.Equal(
            [
                "/", "/404.html", "/getting-started/", "/guide/", "/guide/calculus/",
                "/guide/compare-groups/", "/guide/draw-charts/", "/guide/fit-data/", "/guide/move-from-math-net/",
                "/guide/probability/", "/guide/solve-equations/", "/guide/use-fsharp/",
                "/learn/", "/library/", "/library/accuracy/", "/library/shapes/",
                "/numbers/", "/numbers/counting/",
                "/privacy/", "/probability--chance/", "/probability/coin-counts/", "/probability/coin-flips/",
                "/search/",
            ],
            site.Pages.Keys.Order(StringComparer.Ordinal));

        var page = TestSite.ReadPage(site, "/probability/coin-counts/");
        Assert.Contains("""<meta name="description" content="How many heads.">""", page);
        Assert.Contains("""<a href="/probability--chance/">Probability &amp; chance</a></li></ol>""", page);
        Assert.Contains(
            "Read first:<a href=\"/numbers/counting/\">Counting</a>," +
            "<a href=\"/probability/coin-flips/\">Coin flips</a>",
            page);
        Assert.Contains(
            """
            <details open><summary>Probability &amp; chance</summary><ul>
            <li><a href="/probability--chance/">Overview</a></li>
            <li><a href="/probability/coin-flips/">Coin flips</a></li>
            <li><a href="/probability/coin-counts/" aria-current="page">Coin counts</a></li>
            </ul></details>
            """.ReplaceLineEndings(""),
            page);

        // the next lesson can be in another subject, and the last lesson has none
        var first = TestSite.ReadPage(site, "/numbers/counting/");
        Assert.Contains("""<a rel="next" href="/probability/coin-flips/">Coin flips</a>""", first);
        Assert.DoesNotContain("rel=\"prev\"", first);
        Assert.Contains("""<a rel="prev" href="/probability/coin-flips/">Coin flips</a>""", page);
        Assert.DoesNotContain("rel=\"next\"", page);
    }

    [Fact]
    public void Build_WhenALessonIsNotListed_PublishesItOnlyAsADraft()
    {
        (string, string)[] files = [("Index.md", Index), .. Lessons, ("Learn/Probability/Dice.md", "# Dice")];

        Assert.DoesNotContain("/probability/dice/", TestSite.Build(files).Pages.Keys);
        Assert.Contains("/probability/dice/", TestSite.Build(files).Drafts); // so the build can say that it left it out
        Assert.Contains("/probability/dice/", TestSite.Build(files, withDrafts: true).Drafts);
        Assert.Contains(
            "<h1>Dice</h1>",
            TestSite.ReadPage(TestSite.Build(files, withDrafts: true), "/probability/dice/"));
    }

    [Fact]
    public void Build_WhenASubjectHasNoLesson_NamesIt()
    {
        var site = TestSite.Build([("Index.md", $"{Index}\n\n## Geometry"), .. Lessons]);

        Assert.Equal(["Geometry"], site.EmptySubjects);
        Assert.DoesNotContain("/geometry/", site.Pages.Keys);
    }

    [Fact]
    public void Build_WhenAListedLessonHasPlaceholderText_RefusesItUnlessDraftsAreBuilt()
    {
        (string, string)[] files =
        [
            ("Index.md", "# Learn maths\n\n## Numbers\n\n- [Counting](Learn/Counting.md)"),
            ("Learn/Counting.md", "# Counting\n\nPLACEHOLDER."),
        ];

        Assert.Equal(
            "content/Learn/Counting.md(3): replace the PLACEHOLDER text",
            Assert.Single(TestSite.Build(files).Mistakes).ToString());
        Assert.Empty(TestSite.Build(files, withDrafts: true).Mistakes);
    }

    [Theory]
    [InlineData("- Coin flips", "start with a link to the lesson")]
    [InlineData("- [Coins](Learn/Coins.md)", "there is no page at Learn/Coins.md")]
    [InlineData("- [Flips](Learn/Probability/CoinFlips.md)", "Learn/Probability/CoinFlips.md is already in the list")]
    [InlineData(
        "- [Dice](Learn/Probability/Dice.md) What a throw Needs before it counts.",
        "the summary ends at Needs, so a link must follow it")]
    [InlineData(
        "- [Dice](Learn/Probability/Dice.md) What it Needs to win. Needs [counting](Learn/Numbers/Counting.md).",
        "the summary ends at Needs, so a link must follow it")]
    public void Build_WhenAnItemOfTheContentsIsWrong_NamesTheLine(string item, string message)
    {
        var site = TestSite.Build(
            [("Index.md", $"{Index}\n{item}"), .. Lessons, ("Learn/Probability/Dice.md", "# Dice")]);

        Assert.Equal($"content/Index.md(12): {message}", Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenTheContentsHoldSomethingElse_NamesTheLine()
    {
        var site = TestSite.Build([("Index.md", $"{Index}\n\n> A quotation that no page would show."), .. Lessons]);

        Assert.Equal(
            "content/Index.md(13): only ## subjects, sentences and lists of lessons go in this file",
            Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenTheContentsHoldAnEquation_NamesTheLine()
    {
        var site = TestSite.Build([("Index.md", $"{Index}\n\nSums of $x$."), .. Lessons]);

        Assert.Equal(
            "content/Index.md(13): lists show these words without formatting, so use no equation here",
            Assert.Single(site.Mistakes).ToString());
    }

    [Theory]
    [InlineData("## Learn", "a page of the site already has the address /learn/")]
    [InlineData("## Library", "a page of the site already has the address /library/")]
    [InlineData("## Search", "a page of the site already has the address /search/")]
    [InlineData("## Guide", "a page of the site already has the address /guide/")]
    [InlineData("## Getting started", "a page of the site already has the address /getting-started/")]
    [InlineData(
        "## Odd {#../../escape}",
        "/../../escape/ cannot be an address. Use letters, digits and -, as in {#linear-algebra}")]
    public void Build_WhenASubjectCannotHaveItsAddress_NamesTheLine(string heading, string message)
    {
        var site = TestSite.Build([("Index.md", $"{Index}\n\n{heading}"), .. Lessons]);

        Assert.Equal($"content/Index.md(13): {message}", Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenAListHasNoSubject_NamesTheLine()
    {
        const string index = """
            # Learn maths

            - [Coin flips](Learn/Probability/CoinFlips.md) Heads or tails.
            - [Counting](Learn/Numbers/Counting.md) What a number is for.
            """;

        var site = TestSite.Build([("Index.md", index), .. Lessons]);

        Assert.Equal("content/Index.md(3): put a ## subject above this list", Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenTwoSpacesFollowNeeds_ReadsTheLinkAfterThem()
    {
        var item = "- [Dice](Learn/Probability/Dice.md) Six faces. Needs  [counting](Learn/Numbers/Counting.md).";

        var site = TestSite.Build(
            [("Index.md", $"{Index}\n{item}"), .. Lessons, ("Learn/Probability/Dice.md", "# Dice")]);

        Assert.Empty(site.Mistakes);
    }

    [Fact]
    public void Build_WhenALessonNeedsALaterOne_NamesTheLine()
    {
        const string index = """
            # Learn maths

            ## Probability

            - [Coin counts](Learn/Probability/CoinCounts.md) Needs [flips](Learn/Probability/CoinFlips.md).
            - [Coin flips](Learn/Probability/CoinFlips.md) Heads or tails.
            """;

        var site = TestSite.Build([("Index.md", index), .. Lessons]);

        Assert.Equal(
            "Learn/Probability/CoinCounts.md needs Learn/Probability/CoinFlips.md, so list that one first",
            Assert.Single(site.Mistakes).Message);
    }
}
