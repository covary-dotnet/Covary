using System.Net;
using System.Text.RegularExpressions;

namespace Covary.Site.Tests.Learn;

public class CodeStepTests
{
    [Fact]
    public void Build_WhenTwoBlocksRun_SharesTheirVariables()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            using Covary.Numerics.Distributions;

            var flips = new Binomial(trials: 3, successProbability: 0.6);
            ```

            ```csharp {#two-heads}
            Show($"{flips.Probability(2):F3}");
            ```

            Look at [two heads](#two-heads).
            """);

        // 3 * 0.6^2 * 0.4 = 0.432
        Assert.Contains("<pre><samp>0.432</samp></pre>", page);
        Assert.Contains("""<pre id="two-heads"><code>""", page);
        Assert.Contains("""<a href="/probability/coin-flips/#two-heads">two heads</a>""", page);
    }

    [Fact]
    public void Build_WhenABlockShowsTwoResults_PutsBothBelowIt()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            var flips = 3;
            ```

            ```csharp
            Show("heads");
            Show("tails");
            ```

            The end.
            """);

        Assert.Matches("<samp>heads</samp>.*<samp>tails</samp>.*The end.", page);
    }

    [Fact]
    public void Build_WhenCodeAndResultHoldHtml_EscapesThem()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            Show("<b>heads</b>");
            ```
            """);

        Assert.Contains("Show(<span>&quot;&lt;b&gt;heads&lt;/b&gt;&quot;</span>);</code>", page);
        Assert.Contains("<pre><samp>&lt;b&gt;heads&lt;/b&gt;</samp></pre>", page);
    }

    [Theory]
    [InlineData("var x = 1.5;", "keyword:var literal:1.5")]
    [InlineData("var x = Math.Sqrt(4); // two", "keyword:var type:Math literal:4 quiet:// two")]
    [InlineData("Lazy<double> x = new(() => 1);", "type:Lazy keyword:double keyword:new literal:1")]
    [InlineData("var x = $\"{Math.PI:F2}\";", "keyword:var literal:$\" type:Math literal:: literal:F2 literal:\"")]
    [InlineData("var x = $@\"a{1}\";", "keyword:var literal:$@\" literal:a literal:1 literal:\"")]
    [InlineData("var x = $\"\"\"a{1}\"\"\";", "keyword:var literal:$\"\"\" literal:a literal:1 literal:\"\"\"")]
    [InlineData("var x = \"a\"u8;", "keyword:var literal:\"a\"u8")]
    public void Build_WhenCodeIsShown_ColoursItsParts(string code, string colours)
    {
        var site = TestSite.Build(
            [("Index.md", "# Learn maths"), ("Dice.md", $"# Dice\n\n```csharp\n{code}\n```")],
            withDrafts: true);

        var parts = Regex.Matches(
            site.Pages["/dice/"],
            "<span class=\"text-(keyword|literal|type|quiet)\">(.*?)</span>");
        Assert.Equal(
            colours,
            string.Join(" ", parts.Select(part => $"{part.Groups[1]}:{WebUtility.HtmlDecode(part.Groups[2].Value)}")));
    }

    [Fact]
    public void Build_WhenCodeIsShown_KeepsEveryCharacter()
    {
        const string code =
            "var x = 1;  \n\n\tvar y = \"\"\"\n    a < b\n      c\n    \"\"\";\n" +
            "var isLess = 0<x;\n#if DEBUG\nx = 2;\n#endif\n// the last line";

        var site = TestSite.Build(
            [("Index.md", "# Learn maths"), ("Dice.md", $"# Dice\n\n```csharp\n{code}\n```")],
            withDrafts: true);

        var html = Regex.Match(site.Pages["/dice/"], "<pre><code>.*?</code></pre>", RegexOptions.Singleline).Value;
        Assert.Equal(code, WebUtility.HtmlDecode(Regex.Replace(html, "<[^>]*>", "")));
    }

    [Fact]
    public void Build_WhenAPlotIsShown_DrawsItWithItsTitleForAScreenReader()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            var plot = new Covary.Plots.Plot { Title = "Heads & tails" };
            plot.Bars([0, 1], [0.4, 0.6]);
            Show(plot);
            ```
            """);

        Assert.Contains("""<div role="img" aria-label="Heads &amp; tails"><svg""", page);
    }

    [Fact]
    public void Build_WhenAFigureIsShown_DrawsItWithEveryTitleForAScreenReader()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            var fair = new Covary.Plots.Plot { Title = "Fair" };
            fair.Bars([0, 1], [0.5, 0.5]);
            var bent = new Covary.Plots.Plot { Title = "Bent" };
            bent.Bars([0, 1], [0.4, 0.6]);
            Show(new Covary.Plots.Figure([fair, bent]) { Title = "Two coins" });
            ```
            """);

        Assert.Contains("""<div role="img" aria-label="Two coins. Fair. Bent">""", page);
        // the figure, and each plot with its frame inside it. The icon in the menu is hidden from a screen reader
        Assert.Equal(5, Regex.Count(page, "<svg(?! aria-hidden)"));
    }

    [Theory]
    [InlineData("new Covary.Plots.Plot()", "plot")]
    [InlineData("new Covary.Plots.Figure([new Covary.Plots.Plot()])", "figure")]
    public void Build_WhenAPictureHasNoTitle_NamesTheLine(string picture, string kind)
    {
        var mistakes = TestSite.FindMistakes($"# Coin flips\n\n```csharp\nShow({picture});\n```");

        Assert.Equal(
            $"content/Learn/Probability/CoinFlips.md(4): Give the {kind} a Title (Parameter '{kind}')",
            Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenASliderStartsOnAStep_RunsWithItsStart()
    {
        // 1.2 is 12 steps of 0.1, although 1.2 / 0.1 is not exactly 12 as a double
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            Show($"{Slider("Length", from: 0, to: 4, step: 0.1, start: 1.2):F1}");
            ```
            """);

        Assert.Contains("<pre><samp>1.2</samp></pre>", page);
    }

    [Theory]
    [InlineData("from: 0, to: 4, step: 0.5, start: 1.2", "1.2 is not a whole number of steps of 0.5 from 0")]
    [InlineData("from: 0, to: 1, step: 0.1, start: 1.2", "start ('1.2') must be less than or equal to '1'")]
    [InlineData("from: 2, to: 4, step: 0.1, start: 1.2", "start ('1.2') must be greater than or equal to '2'")]
    [InlineData("from: 4, to: 0, step: 0.1, start: 1.2", "from ('4') must be less than or equal to '0'")]
    [InlineData("from: 0, to: 4, step: 0, start: 1.2", "step ('0') must be a non-negative and non-zero value")]
    public void Build_WhenASliderCannotShowItsStart_NamesTheLine(string range, string message)
    {
        var mistakes = TestSite.FindMistakes($$"""
            # Coin flips

            ```csharp
            Slider("Length", {{range}});
            ```
            """);

        Assert.StartsWith($"content/Learn/Probability/CoinFlips.md(4): {message}", Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenABlockHasSliders_PutsThemBetweenTheCodeAndItsResult()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ```csharp
            var length = Slider("Length <cm>", from: 0, to: 4, step: 0.1, start: 1.2);
            Show($"{length * Slider("Width", from: 1, to: 2, step: 0.5, start: 2):F1}");
            ```
            """);

        Assert.Matches("</code></pre>.*Length &lt;cm&gt;.*Width.*<samp>2.4</samp>", page);
        Assert.Contains("""type="range" autocomplete="off" min="0" max="4" step="0.1" value="1.2">""", page);
        Assert.Contains("""type="range" autocomplete="off" min="1" max="2" step="0.5" value="2">""", page);
        Assert.Contains("data-lesson=\"Learn/Probability/CoinFlips.md\"", page);
    }

    [Fact]
    public void Build_WhenALessonHasNoSlider_LoadsNoCode()
    {
        var page = TestSite.BuildLesson("# Coin flips\n\n```csharp\nShow(\"heads\");\n```\n");

        Assert.DoesNotContain("sliders.js", page);
        Assert.DoesNotContain("_framework", page);
    }

    [Fact]
    public void Run_WhenAReaderMovesTheSliders_GivesEachItsValue()
    {
        const string text = """
            # Coin flips

            ```csharp
            var length = Slider("Length", from: 0, to: 4, step: 0.1, start: 1.2);
            ```

            ```csharp
            var width = Slider("Width", from: 1, to: 2, step: 0.5, start: 2);
            Show($"{length:F1} by {width:F1}");
            ```
            """;
        var lesson = TestSite.Compile([("Flips.md", text)])("Flips.md");

        lesson.Run([3.5, 1.5]);

        Assert.Equal("<pre><samp>3.5 by 1.5</samp></pre>", lesson.Steps[1].Html);
        Assert.Equal(1.2, Assert.Single(lesson.Steps[0].Sliders).Start);
    }

    [Fact]
    public void Build_WhenTheCodeFailsAtTheEndOfASlider_NamesTheSliderAndTheLine()
    {
        var mistakes = TestSite.FindMistakes("""
            # Coin flips

            ```csharp
            var weight = Slider("Weight", from: 0, to: 1, step: 0.5, start: 0.5);
            var bias = Slider("Bias", from: 0, to: 2, step: 0.5, start: 0.5);
            if (bias > 1) throw new InvalidOperationException("the coin is lost");
            ```
            """);

        Assert.Equal(
            "content/Learn/Probability/CoinFlips.md(6): with Bias at 2, the coin is lost",
            Assert.Single(mistakes));
    }

    [Theory]
    [InlineData("if (trials > 5) Slider(\"More\", from: 0, to: 1, step: 1, start: 0);", 9)]
    [InlineData("Slider(\"Heads\", from: 0, to: trials, step: 1, start: 0);", 0)]
    public void Build_WhenASliderChangesTheOthers_NamesItAndTheBlock(string code, int end)
    {
        var mistakes = TestSite.FindMistakes($"""
            # Coin flips

            ```csharp
            var trials = Slider("Trials", from: 0, to: 9, step: 1, start: 3);
            ```

            ```csharp
            {code}
            ```
            """);

        Assert.Contains(
            $"content/Learn/Probability/CoinFlips.md(8): with Trials at {end}, this block has other sliders", mistakes);
    }

    [Fact]
    public void Build_WhenCodeThrows_NamesTheLineThatThrew()
    {
        var mistakes = TestSite.FindMistakes("""
            # Coin flips

            ```csharp
            Show("heads");
            Show("tails");
            throw new InvalidOperationException("the coin is lost");
            ```
            """);

        Assert.Equal("content/Learn/Probability/CoinFlips.md(6): the coin is lost", Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenLinesEndTheWindowsWay_RunsTheCode()
    {
        var page = TestSite.BuildLesson("# Coin flips\r\n\r\n```csharp\r\nShow(\"heads\");\r\n```\r\n");

        Assert.Contains("<pre><samp>heads</samp></pre>", page);
    }

    [Fact]
    public void Build_WhenABlockIsIndented_SaysThatItDidNotRun()
    {
        var mistakes = TestSite.FindMistakes("""
            # Coin flips

            - A list

              ```csharp
              Show("heads");
              ```
            """);

        Assert.StartsWith("content/Learn/Probability/CoinFlips.md(5): this code did not run", Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenABlockIsInsideALongerFence_ShowsItWithoutRunningIt()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            ````markdown
            ```csharp
            this is not C#
            ```
            ````
            """);

        Assert.Contains("this is not C#", page);
        Assert.DoesNotContain("<samp>", page);
    }
}
