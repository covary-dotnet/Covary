namespace Covary.Site.Tests.Learn;

public class LessonGeneratorTests
{
    [Fact]
    public void Generate_WhenCodeHasATypeError_ReportsItsLineInTheMarkdown()
    {
        var errors = TestSite.FindErrors("Learn/CoinFlips.md", """
            # Coin flips

            ```csharp
            var flips = 3;
            ```

            ```csharp
            Show(flip);
            ```
            """);

        Assert.StartsWith("/content/Learn/CoinFlips.md(8,6): error CS0103", Assert.Single(errors));
    }

    [Fact]
    public void Generate_WhenABraceIsMissing_ReportsOnlyThatBlock()
    {
        var errors = TestSite.FindErrors("Learn/CoinFlips.md", """
            # Coin flips

            ```csharp
            if (true) {
            ```

            ```csharp
            Show("heads");
            ```
            """);

        Assert.Equal("/content/Learn/CoinFlips.md(4,12): error CS1513: } expected", Assert.Single(errors));
    }

    [Theory]
    [InlineData("Learn/Fair Bets.md")]
    [InlineData("Learn/fair-bets.md")]
    [InlineData("Learn/Fair_Bets/Coins.md")]
    public void Generate_WhenAFileNameHasOtherCharacters_NamesTheFile(string name)
    {
        var errors = TestSite.FindErrors(name, "# Fair bets");

        Assert.StartsWith($"/content/{name}(1,1): error LESSON1: use only letters and digits", Assert.Single(errors));
    }

    [Fact]
    public void Generate_WhenAUsingIsUnknown_ReportsItsLineInTheMarkdown()
    {
        var errors = TestSite.FindErrors("Learn/CoinFlips.md", """
            # Coin flips

            ```csharp
            using System.Text;
            using Covary.Missing;
            ```
            """);

        Assert.StartsWith("/content/Learn/CoinFlips.md(5,14): error CS0234", Assert.Single(errors));
    }
}
