using System.Text.RegularExpressions;
using Covary.Site.Docs;
using Covary.Site.Docs.Library;
using Covary.Site.Shared.Code;

namespace Covary.Site.Tests.Docs;

public class TextPagesTests
{
    private static readonly IReadOnlyDictionary<string, string> Pages =
        TextPages.Write(TestSite.Library, TestSite.Accuracy);

    [Fact]
    public void Write_ForTheLibrary_ListsEveryTypeInTheContents()
    {
        var contents = Pages["/llms.txt"];

        Assert.StartsWith("# Covary\n\n> Maths for .NET", contents.ReplaceLineEndings("\n"));
        Assert.Contains("dotnet add reference ../Covary/src/Covary.Numerics\n", contents.ReplaceLineEndings("\n"));
        Assert.All(
            Pages.Keys.Where(address => address != "/llms.txt"),
            address => Assert.Contains($"(https://covary.org{address})", contents));
    }

    [Fact]
    public void Write_ForAPackage_HasItsExample() =>
        Assert.Contains(TestSite.Library[0].Example, Pages["/library/numerics/index.md"]);

    [Fact]
    public void Write_ForAType_HasItsMembersAsMarkdown()
    {
        CodePart[] signature = [new("void ", ""), new("Grow", ""), new("()", "")];
        var type = TestSite.Library[0].Types[0] with
        {
            Name = "Disc<T>",
            Address = "/library/shapes/disc/",
            Declaration = [new("class ", ""), new("Disc<T>", "")],
            Comment = Comment(
                "Area $r < 2$, or\n    <a href=\"/library/shapes/row/#Of\"><code>Row</code></a>.",
                "One.<p>Two &lt; 3.</p><pre><code>if (a)\n    b();</code></pre>"),
            Groups = [new(null, [new("Grow", signature, 1, Comment("Grows."))])],
        };
        var pages = TextPages.Write([TestSite.Package with { Types = [type] }], TestSite.Accuracy);

        var expected = $"""
            # Disc<T>

            ```csharp
            using {type.Namespace};

            class Disc<T>
            ```

            Area $r < 2$, or
            [`Row`](https://covary.org/library/shapes/row/index.md).

            One.

            Two < 3.

            ```csharp
            if (a)
                b();
            ```

            ## Grow

            ```csharp
            void Grow()
            ```

            Grows.

            """;
        Assert.Equal(expected.ReplaceLineEndings("\n"), pages["/library/shapes/disc/index.md"]);
    }

    [Fact]
    public void Write_ForAMember_HasItsNameInTheHeading()
    {
        var vector = Pages["/library/numerics/linear-algebra/vector/index.md"];

        Assert.Contains("\n## operator *\n", vector);
        Assert.Contains("\n## this\n", vector);
        Assert.All(Pages.Values, page => Assert.DoesNotMatch("\n## (ctor|op_|.*(-[0-9]|[{(]))", page));
    }

    [Fact]
    public void Write_ForEveryType_LeavesNoHtmlAndNoBrokenLink()
    {
        // an area has no text of its own, and the guide has pictures
        var others = TestSite.Library.SelectMany(package => package.Areas).Select(area => area.Address)
            .Concat(Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "assets", "guide"))
                .Select(file => $"/guide/{Path.GetFileName(file)}"));
        var places = Pages.Keys.Concat(others).ToHashSet();

        Assert.All(Pages, page =>
        {
            var text = Regex.Replace(page.Value, "```.*?```|`[^`\n]*`", "`", RegexOptions.Singleline);
            Assert.DoesNotMatch("</?(p|a|code|pre)\\b|&(lt|gt|amp|quot);", text);

            foreach (Match link in Regex.Matches(page.Value, @"\]\(https://covary\.org([^)]*)\)"))
            {
                Assert.Contains(link.Groups[1].Value, places);
            }
        });
    }

    [Fact]
    public void Write_ForTheAccuracy_GivesEachRowAsManyColumnsAsItsHead()
    {
        var tables = Regex.Matches(Pages["/library/accuracy/index.md"], @"(?m)(^\|.*\n)+");

        Assert.Equal(2, tables.Count);
        Assert.All(tables, table =>
        {
            // a program reads | as the start of a column, also inside code, but not \|
            var rows = table.Value.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Single(rows.Select(row => Regex.Count(row, @"(?<!\\)\|")).Distinct());
        });
    }

    private static LibraryComment Comment(string summary, string remarks = "") =>
        new(summary, summary, remarks, "", "", [], []);
}
