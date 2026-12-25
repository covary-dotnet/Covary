using System.Net;
using System.Text.RegularExpressions;
using Covary.Lessons;
using Covary.Site.Build;
using Covary.Site.Docs;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;

namespace Covary.Site.Tests.Build;

public class PageTests
{
    [Fact]
    public void Build_WhenALessonHasSections_ListsThemOnThePage()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ## The mean, $np$

            ### A detail

            ## Many *flips* of `Coin`
            """);

        Assert.Contains("<h1>Coin flips</h1>", page);
        Assert.Contains(
            """
            <ul><li><a href="#the-mean-">The mean, np</a></li>
            <li><a href="#many-flips-of-coin">Many flips of Coin</a></li></ul>
            """.ReplaceLineEndings(""),
            page);
    }

    [Fact]
    public void Build_WhenWordsHoldHtmlCharacters_EscapesThem()
    {
        const string lesson = """# Heads & "tails" < 1 &lt; 2""";
        const string escaped = "Heads &amp; &quot;tails&quot; &lt; 1 &lt; 2";

        const string summary = "Both &quot;a&quot; &amp; &quot;b&quot; &lt; 1.";

        var site = TestSite.Build(
            ("Index.md", """
                # Sines & cosines

                ## Heads & tails

                - [Coin flips](Learn/CoinFlips.md) Both "a" & "b" < 1.
                - [Dice](Learn/Dice.md) Needs [flips](Learn/CoinFlips.md).
                """),
            ("Learn/CoinFlips.md", lesson),
            ("Learn/Dice.md", "# Dice\n\n## Odds & ends"));

        var flips = TestSite.ReadPage(site, "/coin-flips/");
        Assert.Contains($"<title>{escaped}: Covary</title>", flips);
        Assert.Contains($"content=\"{summary}\"", flips);
        Assert.Contains($"<h1>{escaped}</h1>", flips);
        Assert.Contains($"<a href=\"/coin-flips/\" aria-current=\"page\">{escaped}</a>", flips);

        var dice = TestSite.ReadPage(site, "/dice/");
        Assert.Contains($"Read first:<a href=\"/coin-flips/\">{escaped}</a>", dice);
        Assert.Contains($"<a rel=\"prev\" href=\"/coin-flips/\">{escaped}</a>", dice);
        Assert.Contains("<a href=\"#odds--ends\">Odds &amp; ends</a>", dice);

        var subject = TestSite.ReadPage(site, "/heads--tails/");
        Assert.Contains("<h1>Heads &amp; tails</h1>", subject);
        Assert.Contains($"<a href=\"/coin-flips/\">{escaped}</a><p>{summary}</p>", subject);

        Assert.Contains("<h1>Sines &amp; cosines</h1>", TestSite.ReadPage(site, "/"));
        Assert.Contains("<span>Heads &amp; tails</span>", TestSite.ReadPage(site, "/"));
        Assert.Contains("<h2><a href=\"/heads--tails/\">Heads &amp; tails</a>", TestSite.ReadPage(site, "/learn/"));
    }

    [Fact]
    public void Build_WhenTheContentsHaveWords_PutsThemOnTheirPages()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\nStart here.\n\n## Games\n\nOf chance.\n\n- [Dice](Learn/Dice.md)"),
            ("Learn/Dice.md", "# Dice"));

        var home = TestSite.ReadPage(site, "/");
        Assert.Contains("<html lang=\"en\">", home);
        Assert.Contains("content=\"Start here.\"", home);
        Assert.Contains("<p>Start here.</p>", home);
        Assert.DoesNotContain("/drawings/", home); // there is none of games

        var subject = TestSite.ReadPage(site, "/games/");
        Assert.Contains("content=\"Of chance.\"", subject);
        Assert.Contains("<p>Of chance.</p>", subject);

        Assert.Matches("Games</a></h2>.*<a href=\"/dice/\">Dice</a>", TestSite.ReadPage(site, "/learn/"));
    }

    [Fact]
    public void Build_WhenTheHomePageShowsCholesky_HasTheRightNumbers()
    {
        // KaTeX keeps what it was given for a screen reader. The colours do not matter here
        var site = TestSite.Build(("Index.md", "# Learn maths"));
        var home = Regex.Replace(WebUtility.HtmlDecode(site.Pages["/"]), @"\\textcolor\{#\w+\}\{(.*?)\}", "$1");

        // the product of the last two has 2 * 2 = 4, 2 * 1 = 2 and 1 * 1 + root(2) * root(2) = 3
        Assert.Contains(@"\begin{pmatrix} 4 & 2 \\ 2 & 3 \end{pmatrix} =", home);
        Assert.Contains(@"\begin{pmatrix} 2 & 0 \\ 1 & \sqrt{2} \end{pmatrix}", home);
        Assert.Contains(@"\begin{pmatrix} 2 & 1 \\ 0 & \sqrt{2} \end{pmatrix}", home);

        Assert.Contains(@"\sqrt{4} = 2<", home);
        Assert.Contains(@"2 \div 2 = 1<", home);
        Assert.Contains(@"\sqrt{3 - 1^2} = \sqrt{2}<", home);
        Assert.Contains("/katex/", home);
    }

    [Theory]
    [InlineData("[us](https://example.com/Index.md)", "https://example.com/Index.md")]
    [InlineData("[lesson](CoinFlips.md)", "/probability/coin-flips/")]
    [InlineData("[home](../../Index.md)", "/")]
    [InlineData("[subject](../../Index.md#probability)", "/probability/")]
    [InlineData("[here](#heads)", "/probability/coin-flips/#heads")]
    public void Build_WhenALinkIsKnown_FollowsIt(string link, string address)
    {
        Assert.Contains($"<p><a href=\"{address}\">", TestSite.BuildLesson($"# Coin flips\n\n## Heads\n\n{link}"));
    }

    [Fact]
    public void Build_WhenThereAreSeveralMistakes_ListsThemAll()
    {
        var mistakes = TestSite.FindMistakes("""
            Heads or [tails](Tails.md).

            #### Heads

            Then [a section](#edges),
            [another](../../Index.md#tails), [the code](code:Binomial) and [nothing]().

            # Tails
            """);

        const string file = "content/Learn/Probability/CoinFlips.md";
        Assert.Equal(
            [
                $"{file}(1): start the file with a # title",
                $"{file}(1): there is no page at Tails.md",
                $"{file}(3): use ## here, so that no level is skipped",
                $"{file}(5): Learn/Probability/CoinFlips.md has nothing called #edges",
                $"{file}(6): Index.md has nothing called #tails",
                $"{file}(6): there is no page at code:Binomial",
                $"{file}(6): this link has no address",
                $"{file}(8): a page has one # title, so use ## here",
            ],
            mistakes);
    }

    [Fact]
    public void Build_WhenALinkLeadsToADraft_NamesTheLine()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\n[Dice](Learn/Dice.md)"),
            ("Learn/Dice.md", "# Dice"));

        Assert.Equal(
            "content/Index.md(3): Learn/Dice.md is a draft, because Index.md does not list it",
            Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenALinkLeadsToASubjectWithoutALesson_NamesTheLine()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\n## Statistics\n\n## Dice\n\n- [Dice](Learn/TwoDice.md)"),
            ("Learn/TwoDice.md", "# Two dice\n\n[Statistics](../Index.md#statistics)"));

        Assert.Equal(
            "content/Learn/TwoDice.md(3): #statistics has no page, because Index.md lists no lesson under it",
            Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenASubjectHasADrawing_ShowsItOnTheHomePage()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\n## Probability\n\n- [Dice](Learn/Dice.md)"),
            ("Learn/Dice.md", "# Dice"));

        Assert.Contains("/drawings/probability.svg#drawing", site.Pages["/"]);
    }

    [Fact]
    public void Build_WhenNothingHasASentence_LeavesOutTheEmptyElements()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\n## Games\n\n- [Dice](Learn/Dice.md)"),
            ("Learn/Dice.md", "# Dice"));

        Assert.DoesNotContain("name=\"description\"", site.Pages["/"] + site.Pages["/games/"] + site.Pages["/dice/"]);
        Assert.Contains(
            "<h1>Games</h1><ol><li><a href=\"/dice/\">Dice</a></li></ol>",
            TestSite.ReadPage(site, "/games/"));
    }

    [Fact]
    public void Build_WhenALessonHasATable_LetsItScroll()
    {
        var site = TestSite.Build(
            [("Index.md", "# Learn maths"), ("Dice.md", "# Dice\n\n| Total |\n|---|\n| 7 |")],
            withDrafts: true);

        Assert.Contains("<div class=\"overflow-x-auto\"><table>", site.Pages["/dice/"]);
    }

    [Fact]
    public void Build_WhenALessonTakesTheAddressOfASubject_NamesTheLesson()
    {
        var site = TestSite.Build(
            ("Index.md", "# Learn maths\n\n## Dice\n\n- [Dice](Learn/Dice.md)"),
            ("Learn/Dice.md", "# Dice"));

        Assert.Equal(
            "content/Learn/Dice.md(1): a page of the site already has the address /dice/",
            Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenTwoFilesHaveOneAddress_NamesBoth()
    {
        var site = TestSite.Build(
            [("Index.md", "# Learn maths"), ("Learn/Dice.md", "# Dice"), ("Dice.md", "# Dice")],
            withDrafts: true);

        Assert.Equal(
            "content/Dice.md(1): Learn/Dice.md already has the address /dice/",
            Assert.Single(site.Mistakes).ToString());
    }

    [Fact]
    public void Build_WhenGivenTheContentFolder_FindsNoMistakes()
    {
        var content = ContentFolder.Read(TestSite.FindFolder("content"));

        var site = SiteBuilder.Build(
            content, Content.Create, [TestSite.Package], TestSite.Accuracy, withDrafts: true);

        Assert.Empty(site.Mistakes);
        Assert.Contains("/probability/binomial-distribution/", site.Pages.Keys);
    }

    [Fact]
    public void Build_WhenATypeHasComments_ShowsAllOfThem()
    {
        var library = LibraryReader.Read(
        [
            ("Covary.Shapes/Averages.cs", """
                namespace Covary.Shapes;
                /// <summary>Of a <see cref="Shape"/>.</summary>
                /// <remarks>Of <see cref="Shape"/>.</remarks>
                public static class Averages
                {
                    extension(double[] values)
                    {
                        /// <summary>A share of <see cref="Shape"/>.</summary>
                        /// <typeparam name="T">A unit.</typeparam>
                        /// <param name="share">Up to 1 <see cref="Shape"/>.</param>
                        /// <returns>A value.</returns>
                        /// <example><code>Quantile(1)</code></example>
                        /// <exception cref="ArgumentException">No values.</exception>
                        public double Quantile<T>(double share) => 0;
                    }
                }
                /// <summary>A shape.</summary>
                public abstract class Shape { }
                """),
        ]);

        var site = TestSite.Build([("Index.md", "# Learn maths")], withDrafts: false, library);

        var page = TestSite.ReadPage(site, "/library/shapes/averages/");

        Assert.Contains("""Of<a href="/library/shapes/shape/"><code>Shape</code></a>.""", page);
        Assert.Contains("Called on<code>", page);
        Assert.Contains("""A share of<a href="/library/shapes/shape/"><code>Shape</code></a>.""", page);
        Assert.Contains("<code>T</code>: A unit.", page);
        Assert.Contains("""<code>share</code>: Up to 1<a href="/library/shapes/shape/">""", page);
        Assert.Contains("<pre data-language=\"csharp\"><code><span>Quantile(<span>1</span>)</span></code></pre>", page);
        Assert.Contains("Returns: A value.", page);
        Assert.Contains("Throws<code>ArgumentException</code>: No values.", page);

        // the summary of the type is at the top, in the list of its package, and as plain words for a search engine
        const string summary = """Of a<a href="/library/shapes/shape/"><code>Shape</code></a>.""";
        Assert.Contains($"<p>{summary}</p>", page);
        Assert.Contains($"<dd>{summary}</dd>", TestSite.ReadPage(site, "/library/shapes/"));
        Assert.Contains("content=\"Of a Shape. For C# and .NET.\"", page);
    }

    [Fact]
    public void Build_WhenAHeadingSaysMainText_StillSkipsToTheStartOfTheText()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            Heads or tails.

            ## Main text

            ## Main:text
            """);

        var target = Regex.Match(page, "href=\"#([^\"]*)\">Skip to the main text").Groups[1].Value;
        Assert.Equal("<article", Assert.Single(Regex.Matches(page, $"<\\w+(?= id=\"{target}\")")).Value);
    }

    [Fact]
    public void Build_ForThePrivacyPage_KeepsCloudflareFromHidingTheAddress() => Assert.Contains(
        "<!--email_off--><a href=\"mailto:hello@covary.org\">hello@covary.org</a><!--/email_off-->",
        TestSite.Build(("Index.md", "# Maths")).Pages["/privacy/"]);

    // slower than the other tests, because it reads all four packages
    [Fact]
    public void Build_WhenGivenTheLibrary_LinksOnlyToWhatIsThere()
    {
        var content = ContentFolder.Read(TestSite.FindFolder("content"));
        var library = TestSite.Library;

        var pages = SiteBuilder.Build(content, Content.Create, library, TestSite.Accuracy, withDrafts: true).Pages;

        var places = pages
            .SelectMany(page => Regex.Matches(page.Value, " id=\"([^\"]+)\"")
                .Select(id => $"{page.Key}#{id.Groups[1].Value}"))
            .Concat(pages.Keys)
            .Concat(TextPages.Write(library, TestSite.Accuracy).Keys)
            .ToHashSet();
        var links = pages
            .SelectMany(page => Regex.Matches(page.Value, "(?:href|src)=\"([^\"]*)\"")
                .Select(link => link.Groups[1].Value)
                .Select(link => link.StartsWith('#') ? page.Key + link : link))
            .Distinct()
            .ToList();

        Assert.Contains("/library/numerics/distributions/binomial/#Probability", places);
        Assert.Contains("/library/numerics/linear-algebra/vector/", links);
        Assert.DoesNotContain(links, link => !places.Contains(link) && !IsFile(link));

        var results = Regex.Matches(pages["/search/"], "\"address\":\"([^\"]*)\"");
        Assert.Empty(results.Select(result => result.Groups[1].Value).Except(places));

        // these come out of the project file and the README of each package
        Assert.All(library, package => Assert.NotEqual("", package.Description));
        Assert.All(library, package => Assert.Contains("using Covary.", package.Example));
        Assert.All(library.SelectMany(package => package.Types), type => Assert.NotEqual("", type.Comment.Summary));
        Assert.Equal("Covary.Numerics", library[0].Name);

        var home = WebUtility.HtmlDecode(pages["/library/"]);
        Assert.All(library, package => Assert.Contains(LibraryWords.Sentence(package.Name), home));
        Assert.All(library, package => Assert.True(SiteAssets.HasDrawing(LibraryWords.Drawing(package.Name))));
        Assert.All(library.SelectMany(package => package.Areas).Where(area => area.Name != ""), area =>
            Assert.NotEqual("", LibraryWords.Sentence($"{area.Package.Name}.{area.Name}")));
        Assert.All(library, package => Assert.Contains($"href=\"{package.Address}\"", home));
        Assert.All(LibraryWords.Tasks, task => Assert.Contains(task.Task, home));
    }

    /// <summary>
    /// Whether a link leads to an asset, to a file on GitHub that is here too, to the commit that is measured, or to
    /// the reported problems.
    /// </summary>
    private static bool IsFile(string link)
    {
        const string gitHub = "https://github.com/covary-org/";
        if (link == $"{gitHub}Covary/commit/{TestSite.Accuracy.Version.Commit}") return true;
        if (link == $"{gitHub}Covary/issues") return true;
        if (link.StartsWith(gitHub))
        {
            var path = Regex.Replace(link, $"^{gitHub}Covary($|/(blob|tree)/main)", "");
            return Path.Exists(TestSite.FindFolder(".") + path);
        }

        // two scripts write these, and no test runs them
        return link.StartsWith("https://") || link.StartsWith("mailto:")
            || link is "/site.css" or "/_framework/dotnet.js"
            || File.Exists(AppContext.BaseDirectory + "assets" + link.Split('#')[0]);
    }

    [Theory]
    [InlineData("Library/Numerics.md", "/library/numerics/")]
    [InlineData("Learn/Learn.md", "/learn/")]
    [InlineData("Search.md", "/search/")]
    [InlineData("Privacy.md", "/privacy/")]
    public void Build_WhenALessonTakesAnAddressOfTheSite_NamesTheLesson(string file, string address)
    {
        var site = TestSite.Build([("Index.md", "# Learn maths"), (file, "# Numerics")], withDrafts: true);

        Assert.Equal(
            $"content/{file}(1): a page of the site already has the address {address}",
            Assert.Single(site.Mistakes).ToString());
    }
}
