using System.Text.RegularExpressions;
using Covary.Site.Build;
using Covary.Site.Docs.Library;
using Jint;

namespace Covary.Site.Tests.Search;

// The functions of search.js that find and describe, on the index of a page. The browser is not here, so nothing
// checks what the script does with the field, the results and the keyboard.
public class SearchTests
{
    private const string Shapes = """
        namespace Covary.Shapes
        {
            /// <summary>Turns a shape towards the x-axis.</summary>
            /// <remarks>It keeps the area. An ellipse can become a circle.</remarks>
            public class Rotation { private Rotation() { } }

            /// <summary>All points at one distance from the center, like a wheel.</summary>
            public class Circle : IShape
            {
                /// <param name="radius">Half the diameter.</param>
                public Circle(double radius) { }

                public double Area => 1;

                /// <summary>The length around it.</summary>
                public double Perimeter() => 1;

                /// <summary>From one side to the other, by the angle.</summary>
                /// <exception cref="System.ArgumentException">The angle is NaN.</exception>
                public double WidthAt(double angle) => 1;
                public double WidthAt(int degrees) => 1;
            }

            public interface IShape
            {
                /// <summary>How much paint it needs.</summary>
                double Area { get; }
            }

            /// <summary>Half a circle.</summary>
            public class Semicircle : IShape
            {
                private Semicircle() { }
                public double Area => 1;
                /// <summary>The place where the area balances.</summary>
                public double Center => 1;
                /// <summary>By the second moment theorem.</summary>
                public double MeasureInertia() => 1;
                /// <summary>How hard it is to spin.</summary>
                public double Inertia => 1;
            }
        }
        """;

    private static readonly SiteResult Site = TestSite.Build(
        [
            ("Index.md", "# Learn maths\n\n## Geometry\n\n- [Round things](Learn/Round.md) What rolls."),
            ("Learn/Round.md", "# Round things\n\nTwo halves of a wheel are $\\frac{2}{2}$. "
                + "A wheel is a *circle* of radius $r$.\n\n`</script>` is only text."),
        ],
        withDrafts: true,
        LibraryReader.Read([("Covary.Shapes/Shapes.cs", Shapes)]));

    private static readonly Engine WithShapes = Load(Site);

    private static readonly Lazy<Engine> WithLibrary =
        new(() => Load(TestSite.Build([("Index.md", "# Learn maths")], TestSite.Library)));

    [Theory]
    [InlineData("circle", "Circle")]
    [InlineData("perim", "Circle.Perimeter")]
    [InlineData("circle perimeter", "Circle.Perimeter")]
    [InlineData("Circle.Perimeter", "Circle.Perimeter")]
    [InlineData("widthat", "Circle.WidthAt")]
    [InlineData("WidthAt", "Circle.WidthAt")]
    [InlineData("wheel", "Circle")]
    [InlineData("diameter", "Circle")] // from its constructor
    [InlineData("nan", "Circle.WidthAt")]
    [InlineData("half", "Semicircle")]
    [InlineData("inertia", "Semicircle.MeasureInertia")] // it works one out, and the property has one
    [InlineData("smt", "Semicircle.MeasureInertia")] // second moment theorem
    [InlineData("x-axis", "Rotation")]
    [InlineData("X axis", "Rotation")]
    [InlineData("xaxis", "Rotation")]
    public void Search_WhenGivenWords_FindsTheNameOrWhatItDoes(string query, string first) =>
        Assert.Equal(first, Find(WithShapes, query)[0]);

    [Fact]
    public void Search_WhenAWordIsInManyPlaces_PutsNamesThenSummariesThenTheRest() =>
        Assert.Equal(
            ["Circle", "Semicircle", "Rotation"],
            Find(WithShapes, "circle").Where(name => !name.StartsWith("Circle.")));

    [Fact]
    public void Search_WhenTypesInheritAComment_ShowsItOnceBeforeTheOthers() =>
        Assert.Equal(
            ["Circle.Area", "Semicircle.Center", "Rotation", "IShape.Area", "Semicircle.Area"],
            Find(WithShapes, "area"));

    [Theory]
    [InlineData("cirlce", "circle")] // swapped
    [InlineData("circel", "circle")]
    [InlineData("perimetr", "perimeter")] // left out
    [InlineData("perrimeter", "perimeter")] // one too many
    [InlineData("pirimiter", "perimeter")] // two that are wrong
    public void Search_WhenAWordIsMisspelled_FindsTheClosestAndSaysSo(string query, string word)
    {
        Assert.Equal(Find(WithShapes, word), Find(WithShapes, query));
        Assert.EndsWith($"for {word}, because nothing has {query}", Describe(query));
    }

    [Theory]
    [InlineData("triangle")]
    [InlineData("circle triangle")]
    [InlineData("cir perimetre wheel")]
    [InlineData("axe")] // too short to guess that it is area
    [InlineData("+")]
    [InlineData("fos")] // From one side is not three long words
    public void Search_WhenNoEntryHasEveryWord_FindsNothing(string query)
    {
        Assert.Empty(Find(WithShapes, query));
        Assert.StartsWith($"No results for {query}.", Describe(query));
    }

    [Fact]
    public void Search_WhenLessonsHaveTheWord_FindsThemByTheirText()
    {
        Assert.Equal("Round things", Run(WithShapes, "search(index, 'circle').lessons[0].name"));
        Assert.Equal("Geometry", Run(WithShapes, "index.lessons.at(-1).place"));
        Assert.Equal("What rolls.", Run(WithShapes, "excerptOf(index.lessons.at(-1), ['rolls'])"));

        // and not the sentence before it, where \frac{2}{2} would show as it is written
        Assert.Equal("A wheel is a circle of radius r.", Run(WithShapes, "excerptOf(index.lessons.at(-1), ['wheel'])"));
    }

    [Theory]
    [InlineData("histograms", "Draw a chart")]
    [InlineData("polynomials", "Solve equations")] // from a heading
    public void Search_WhenTheGuideHasTheWord_FindsItsPage(string query, string title) =>
        Assert.Equal(title, Run(WithLibrary.Value, $"search(index, '{query}').lessons[0].name"));

    [Fact]
    public void Search_WhenAWordIsNotInTheSummary_ShowsTheSentenceThatHasIt() =>
        Assert.Equal(
            "radius: Half the diameter.",
            Run(WithShapes, "excerptOf(search(index, 'radius').library[0], ['radius'])"));

    [Fact]
    public void Build_WhenSearchHasNoScript_ListsTheSubjectsAndPackages()
    {
        var page = TestSite.ReadPage(Site, "/search/");

        var menu = Regex.Match(page, """<nav aria-label="Main">.*?</nav>""").Value;

        Assert.Contains("href=\"/search/\"", menu);
        Assert.Contains("Search<", menu); // also where a narrow screen shows only the icon
        Assert.Contains("""<a href="/geometry/">Geometry</a>""", page);
        Assert.Contains("""<a href="/library/shapes/"><code>Covary.Shapes</code></a>""", page);
        Assert.Contains("""<a href="/library/shapes/circle/"><code>Circle</code></a>""", page);
        Assert.Equal(2, Regex.Count(page, "<section id=\"\\w+\" hidden>"));
    }

    // slower than the other tests, because it reads all four packages
    [Theory]
    [InlineData("percentile", "SampleStatistics.Quantile")]
    [InlineData("chol", "Cholesky<T>")]
    [InlineData("average", "SampleStatistics.Mean")]
    [InlineData("variance", "SampleStatistics.SampleVariance")]
    [InlineData("standard deviation", "SampleStatistics.SampleStandardDeviation")]
    [InlineData("t-test", "HypothesisTest.WelchT")]
    [InlineData("welch", "HypothesisTest.WelchT")]
    [InlineData("normal cdf", "Normal.CumulativeProbability")]
    [InlineData("svd", "Svd<T>")]
    [InlineData("root", "Root")]
    [InlineData("solve", "Lu.Solve")]
    [InlineData("matrix multiply", "Matrix<T>")]
    [InlineData("multiply matrices", "Matrix<T>")]
    [InlineData("matrix multiplication", "Matrix<T>")]
    [InlineData("stddev", "SampleStatistics.SampleStandardDeviation")]
    [InlineData("fourier", "FourierTransform")]
    public void Search_WhenGivenTheLibrary_FindsWhatItIsCalledHere(string query, string name) =>
        Assert.Equal(name, Find(WithLibrary.Value, query)[0]);

    /// <summary>The names in the library, the best first.</summary>
    private static string[] Find(Engine engine, string query) =>
        Run(engine, $"search(index, '{query}').library.map(entry => entry.name).join()")
            .Split(',', StringSplitOptions.RemoveEmptyEntries);

    private static string Describe(string query) =>
        Run(WithShapes, $"describe('{query}', search(index, '{query}'))");

    private static string Run(Engine engine, string code) => engine.Evaluate(code).AsString();

    private static Engine Load(SiteResult site) => new Engine()
        .Execute("const document = { addEventListener() { }, querySelector() { return null; } };")
        .Execute(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "assets", "search.js")))
        .SetValue("json", Regex.Match(site.Pages["/search/"], "id=\"index\">(.*?)</script>").Groups[1].Value)
        .Execute("const { lessons, library } = JSON.parse(json);")
        .Execute("const index = { lessons: lessons.map(readEntry), library: library.map(readEntry) };");
}
