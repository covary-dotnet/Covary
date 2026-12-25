using System.Net;
using System.Text.RegularExpressions;
using Covary.Site.Build;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;
using Covary.Site.Shared.Prose;

namespace Covary.Site.Tests.Docs.Library;

public class LibraryPagesTests
{
    private static readonly SiteResult Site = BuildLibrary("""
        namespace Covary.Shapes
        {
            /// <summary>No answer.</summary>
            public class Problem { private Problem() { } }
        }
        namespace Covary.Shapes.LinearAlgebra
        {
            /// <summary>A grid of numbers, e.g. a table. It is never empty.</summary>
            public class Grid<T>
            {
                private Grid() { }
                public int Rows => 1;
                public T this[int row, int column] => default!;
            }
            public class Row { }
        }
        """);

    [Fact]
    public void Build_WhenAPackageHasAreas_ListsTheirTypes()
    {
        var home = TestSite.ReadPage(Site, "/library/");
        Assert.Contains("""<li><a href="/library/" aria-current="page">Library</a></li>""", home);
        Assert.Contains("""<h3><a href="/library/shapes/linear-algebra/">Linear algebra</a></h3></div>""", home);
        Assert.Contains("""<a href="/library/shapes/linear-algebra/grid/"><code>Grid&lt;T&gt;</code></a>""", home);
        Assert.Contains("""<a href="/library/shapes/problem/"><code>Problem</code></a>""", home);

        var package = TestSite.ReadPage(Site, "/library/shapes/");
        Assert.Contains(">dotnet add reference ../Covary/src/Covary.Shapes</code>", package);
        Assert.Contains("""<a href="/library/shapes/" aria-current="page">Shapes</a>""", package);
        Assert.Contains("<h2>Types</h2>", package);
        Assert.Matches("Linear algebra</a></h2>.*<dt><a href=\"/library/shapes/linear-algebra/grid/\">", package);

        var area = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/");
        Assert.Contains("using Covary.Shapes.LinearAlgebra;", area);
        Assert.Contains("<dd>A grid of numbers, e.g. a table. It is never empty.</dd>", area);
    }

    [Theory]
    [InlineData("/library/shapes/", "Library")]
    [InlineData("/library/shapes/problem/", "Library / Covary.Shapes")]
    [InlineData("/library/shapes/linear-algebra/", "Library / Covary.Shapes")]
    [InlineData("/library/shapes/linear-algebra/grid/", "Library / Covary.Shapes / Linear algebra")]
    public void Build_WhenAPageIsInTheLibrary_LeadsBackUp(string address, string path)
    {
        var page = TestSite.ReadPage(Site, address);
        var breadcrumb = Regex.Match(page, """<nav aria-label="Breadcrumb">(.*?)</nav>""").Groups[1].Value;

        Assert.Equal(path, Regex.Replace(breadcrumb, "<.*?>", "").Replace("/", " / "));
    }

    [Fact]
    public void Build_WhenAPageIsInTheLibrary_ShowsTheSameTreeAndWhatIsBesideIt()
    {
        var tree = ReadTree("/library/shapes/linear-algebra/grid/");
        Assert.Contains(
            """linear-algebra/" aria-current="true" data-part="shapes-linear-algebra">Linear algebra</a>""", tree);
        Assert.DoesNotContain("linear-algebra/grid/", tree);
        Assert.Contains("""href="/library/shapes/" aria-current="page""", ReadTree("/library/shapes/"));
        Assert.Contains("""href="/library/accuracy/">Accuracy</a>""", tree);

        // the types beside a type are below it, and not in the tree
        var type = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/grid/");
        var beside = Regex.Match(type, """<nav aria-label="Linear algebra">(.*?)</nav>""").Groups[1].Value;
        Assert.Contains("linear-algebra/row/", beside);
        Assert.DoesNotContain("linear-algebra/grid/", beside);
        Assert.DoesNotContain("/library/shapes/problem/", beside);
    }

    [Fact]
    public void Build_ForEveryPageUnderLibrary_ShowsTheTree()
    {
        var addresses = Site.Pages.Keys.Where(address => address.StartsWith("/library")).ToList();
        Assert.Contains(AccuracyPage.Address, addresses);

        Assert.DoesNotContain(addresses, address =>
            !TestSite.ReadPage(Site, address).Contains("""<nav aria-label="Library">"""));

        // and the page marks itself there
        Assert.Contains("""href="/library/accuracy/" aria-current="page">""", ReadTree(AccuracyPage.Address));
    }

    [Fact]
    public void Build_WithoutLessons_MakesASiteAboutTheLibrary()
    {
        var files = new[] { ("Index.md", "# Learn maths"), ("Learn/Dice.md", "# Dice\n\nPLACEHOLDER") };
        var content = new ContentFolder(files.Select(file => new MarkdownFile(file.Item1, file.Item2)));
        var site = SiteBuilder.Build(
            content,
            TestSite.Compile(files),
            TestSite.Library,
            TestSite.Accuracy,
            withDrafts: false,
            withLessons: false);

        Assert.Empty(site.Mistakes);
        Assert.DoesNotContain(site.Pages.Keys, address => address is "/learn/" or "/dice/");

        var home = TestSite.ReadPage(site, "/");
        Assert.Contains("<h1>Maths for .NET</h1>", home);
        Assert.Contains("""href="/library/numerics/">Numerics</a>""", home);
        Assert.Contains("""href="/getting-started/">Getting started</a>""", home);

        Assert.Contains("""<a href="/library/accuracy/">See how accurate it is</a>""", home);
        Assert.Matches("""<footer>.*href="/library/accuracy/">Accuracy</a>""", home);

        var start = TestSite.ReadPage(site, "/getting-started/");
        Assert.Contains("<h1>Getting started</h1>", start);
        Assert.Contains("dotnet new console -o MyMaths<", start);
        Assert.Contains("dotnet add reference ../Covary/src/Covary.Numerics<", start);

        Assert.All(site.Pages.Values, page => Assert.DoesNotContain("href=\"/learn/", page));
        Assert.All(site.Pages.Values, page => Assert.DoesNotContain("Lessons</", page));
    }

    [Fact]
    public void Build_WhenAPageExists_SaysItsAddressOnTheWeb()
    {
        Assert.Contains(
            """<link rel="canonical" href="https://covary.org/library/shapes/problem/" />""",
            Site.Pages["/library/shapes/problem/"]);
        Assert.DoesNotContain("canonical", Site.Pages["/404.html"]);
    }

    private static string ReadTree(string address) => Regex.Match(
        TestSite.ReadPage(Site, address), """<nav aria-label="Library">(.*?)</nav>""").Groups[1].Value;

    [Fact]
    public void Build_WhenATypeHasAPage_ShowsItsNamespaceAndMembers()
    {
        var grid = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/grid/");
        Assert.Contains("<code>using Covary.Shapes.LinearAlgebra;</code>", grid);
        Assert.Matches("<dt id=\"Rows\"><p><code>(<[^>]*>)*int(<[^>]*>)* ?</code></p><p><code>(<[^>]*>)*Rows<", grid);

        // ReadPage leaves out spaces beside a tag, and these must stay
        var text = Regex.Replace(Site.Pages["/library/shapes/linear-algebra/grid/"], "<[^>]*>", "");
        Assert.Contains("this[int row, int column]", text);

        Assert.Contains("<code>using Covary.Shapes;</code>", TestSite.ReadPage(Site, "/library/shapes/problem/"));
    }

    [Fact]
    public void Build_WhenATypeHasMembers_ListsThemOnlyInTheTable()
    {
        var site = BuildLibrary("namespace Covary.Shapes; public class Big { public void Grow() { } }");

        var page = TestSite.ReadPage(site, "/library/shapes/big/");
        Assert.Contains("<h2>Methods</h2><dl>", page);
        Assert.DoesNotContain("""href="#Grow""", page);
    }

    [Theory]
    [InlineData("""<param name="x">Above $\pi$.</param>""")]
    [InlineData("<returns>Twice $x$.</returns>")]
    [InlineData("""<exception cref="System.ArgumentException">$x$ is 0.</exception>""")]
    [InlineData("<example>For $x = 1$ it is 2.</example>")]
    public void Build_WhenOnlyAPartOfAMemberHasMaths_WritesTheEquation(string part)
    {
        var site = BuildLibrary($$"""
            namespace Covary.Shapes;

            /// <summary>A disc.</summary>
            public class Disc
            {
                /// <summary>Doubles a number.</summary>
                /// {{part}}
                public double Double(double x) => 2 * x;
            }
            """);

        var page = site.Pages["/library/shapes/disc/"];
        Assert.Contains("class=\"katex\"", page);
        Assert.Contains("/katex/katex.min.css", page);
    }

    [Theory]
    [InlineData(
        @"$e^{-(x - \mu)^2 / 2\sigma^2} / \sqrt{2\pi\sigma^2}$",
        "e^(-(x - mu)^2 / 2 sigma^2) / sqrt(2 pi sigma^2)")]
    [InlineData(@"half is $\tfrac{1}{2}$, not $\frac{2}{\sqrt{\pi}}$", "half is 1/2, not 2/(sqrt(pi))")]
    [InlineData(@"$\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}$", "[2, 1; 1, 3]")]
    [InlineData(@"$x \sim \mathrm{Beta}(a, b)$", "x ~ Beta(a, b)")]
    [InlineData(@"$z = (x - \bar{x}) / s$ and $J_\nu$", "z = (x - xbar) / s and J_nu")]
    [InlineData(@"$\binom{n}{k}$ and $\sqrt{3}$", "(n choose k) and sqrt(3)")]
    public void ToText_WhenThereIsMaths_ReadsAsWords(string comment, string expected) =>
        Assert.Equal(expected, SiteSetup.ToText(comment));

    [Fact]
    public void Build_WhenACommentHasAMistakeInItsMaths_ShowsTheEquation()
    {
        const string Code = @"namespace Covary.Shapes; /// <summary>Half, or $\frac{1$.</summary>
            public class Disc;";

        var mistake = Assert.Throws<InvalidOperationException>(() => BuildLibrary(Code));
        Assert.StartsWith(@"A comment in src has $\frac{1$: ", mistake.Message);
    }

    [Fact]
    public void Build_WhenACommentHasMaths_WritesTheEquationAndLeavesCodeAlone()
    {
        var site = BuildLibrary("""
            namespace Covary.Shapes;

            /// <summary>The area is $\pi r^2$, which <c>Area("$r$")</c> gives.</summary>
            public class Disc { }
            """);

        var page = site.Pages["/library/shapes/disc/"];
        Assert.Contains("class=\"katex\"", page);
        Assert.Contains("/katex/katex.min.css", page);
        Assert.Contains("<code class=\"whole\">Area(\"$r$\")</code>", page);
        Assert.Contains("content=\"The area is pi r^2, which", page);
    }

    [Fact]
    public void Build_WhenAnExampleHasSeveralLines_StartsThemAllAtTheLeft()
    {
        var site = BuildLibrary("""
            namespace Covary.Shapes;

            /// <summary>A disc.</summary>
            /// <example>
            /// <code>
            /// // two of them
            /// if (one)
            /// {
            ///     Add();
            /// }
            /// </code>
            /// </example>
            public class Disc { }
            """);

        var text = WebUtility.HtmlDecode(Regex.Replace(site.Pages["/library/shapes/disc/"], "<[^>]*>", ""));
        Assert.Contains("// two of them\nif (one)\n{\n    Add();\n}", text);
    }

    private static SiteResult BuildLibrary(string code) => TestSite.Build(
        [("Index.md", "# Learn maths")],
        withDrafts: false,
        LibraryReader.Read([("Covary.Shapes/Code.cs", code)]));
}
