namespace Covary.Site.Tests.Shared.Prose;

public class MarkdownRulesTests
{
    [Theory]
    [InlineData("$$\nx = 1\n\nprose", "close this block with $$ on a line of its own")]
    [InlineData("```text\nheads\n\nprose", "close this block with ``` on a line of its own")]
    [InlineData("```text\nheads\n\n```csharp\nShow(1 + 1);\n```", "close this block with ``` on a line of its own")]
    [InlineData("$$\nx = 1\n\nprose\n\n$$\n", "an equation has no blank lines. Close it with $$ before the next words")]
    [InlineData("```cs\nShow(\"heads\");\n```", "write csharp instead of cs, so that this code runs")]
    [InlineData("```CSharp\nShow(\"heads\");\n```", "write csharp instead of CSharp, so that this code runs")]
    [InlineData("```C#\nShow(\"heads\");\n```", "write csharp instead of C#, so that this code runs")]
    [InlineData(
        "If a<b and c>d",
        "<b and c> is read as HTML. For a smaller-than sign, put a space after <, or use backticks")]
    [InlineData("<b and c>", "only <details> and <summary> work as HTML, with a blank line after them")]
    [InlineData("<!-- a note\n\nprose", "only <details> and <summary> work as HTML, with a blank line after them")]
    [InlineData("<details>\n<summary>Proof</summary>\n\nprose", "close this with </details>, after a blank line")]
    [InlineData("## ", "this heading has no words")]
    [InlineData("## The $x_1$", "a list shows this heading as plain words. $np$ works there, but not $x^2$")]
    [InlineData("## The $x^2$", "a list shows this heading as plain words. $np$ works there, but not $x^2$")]
    [InlineData(
        "<details>\n<summary>Why $x$</summary>\n\nprose\n\n</details>",
        "an equation does not work in a summary, so put it below")]
    [InlineData("[](CoinFlips.md)", "this link has no words")]
    [InlineData(
        "## Coins at <https://example.com>",
        "a heading or a search would leave out https://example.com. Write [words](https://example.com)")]
    public void Build_WhenMarkdownWouldGiveAWrongPage_NamesTheLine(string markdown, string message)
    {
        var mistakes = TestSite.FindMistakes($"# Coin flips\n\n{markdown}");

        Assert.Equal($"content/Learn/Probability/CoinFlips.md(3): {message}", Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenADollarBelongsToNoEquation_SaysHowToWriteIt()
    {
        var mistakes = TestSite.FindMistakes("# Coin flips\n\nso $ x$\n\n$$ x = 1");

        const string message = @"this $ is not part of an equation. Write $x$ on one line without spaces inside, "
            + @"$$ on a line of its own, or \$";
        Assert.Equal(
            [
                $"content/Learn/Probability/CoinFlips.md(3): {message}",
                $"content/Learn/Probability/CoinFlips.md(5): {message}",
            ],
            mistakes);
    }

    [Fact]
    public void Build_WhenATitleIsEmpty_NamesTheLine()
    {
        var mistakes = TestSite.FindMistakes("#");

        Assert.Equal("content/Learn/Probability/CoinFlips.md(1): this heading has no words", Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenTwoThingsShareAName_NamesTheSecond()
    {
        var mistakes = TestSite.FindMistakes("""
            # Coin flips

            ## Heads {#coin}

            ## Tails {#coin}
            """);

        Assert.Equal(
            "content/Learn/Probability/CoinFlips.md(5): #coin is already the name of something on this page",
            Assert.Single(mistakes));
    }

    [Fact]
    public void Build_WhenAProofOpens_ReadsTheMarkdownInside()
    {
        var page = TestSite.BuildLesson("""
            # Coin flips

            <details>
            <summary>Show the proof</summary>

            Heads *or* tails.

            </details>
            """);

        Assert.Contains("<summary>Show the proof</summary><p>Heads<em>or</em>tails.</p></details>", page);
    }
}
