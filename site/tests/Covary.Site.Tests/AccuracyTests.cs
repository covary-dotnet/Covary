using System.Net;
using System.Text.RegularExpressions;
using Covary.Site.Pages;

namespace Covary.Site.Tests;

public class AccuracyTests
{
    private static readonly IReadOnlyList<AccuracyCheck> Checks = TestSite.Accuracy.Checks;

    // its second package gives the page a place for checks of statistics, and it is quicker to build than the real ones
    private static readonly LibraryPackage[] Small =
        [TestSite.Package, TestSite.Package with { Name = "Covary.Statistics" }];

    [Fact]
    public void Measure_ForEveryFile_UsesEachOfItsCases()
    {
        var areas = AccuracyPage.ReadAreas(TestSite.Library).Select(area => area.Name).ToList();

        Assert.All(Checks, check =>
        {
            Assert.Contains(check.Area, areas);
            Assert.StartsWith("https://", check.Url);
            Assert.InRange(check.Worst.Digits, 0, check.Typical);
            Assert.InRange(check.Typical, 0, 16);
        });
        Assert.Equal(Checks.Count, Checks.DistinctBy(check => (check.Area, check.What, check.From)).Count());

        // NIST, then Arb with 1,000 points for each function, less the 141 below 1e-300, then the Gaussian processes
        Assert.Equal(
            [
                9, 9, 9, 11,
                4000, 2859, 2000, 6000, 4000, 5000, 4000, 2000, 6000, 5000,
                56, 56, 56, 56, 56, 56,
            ],
            Checks.Select(check => check.Cases.Count));
    }

    [Fact]
    public void Ask_WhenCovaryHasNoAnswer_NamesTheProblem()
    {
        var thrown = Assert.Throws<AccuracyException>(
            () => AccuracyChecks.Ask("Ei(0)", () => throw new ArgumentException("x is 0")));
        Assert.Equal("The accuracy page has no result for Ei(0). Covary threw: x is 0", thrown.Message);

        thrown = Assert.Throws<AccuracyException>(() => AccuracyChecks.Ask("Ei(0)", () => [1, double.NaN]));
        Assert.Equal("The accuracy page has no result for Ei(0). Covary gave 1, NaN", thrown.Message);
    }

    // each of these would leave out cases or change a number, and the page would still look right
    [Theory]
    [InlineData("nist/Lew.txt", "-213 ", "", "It has 199 values, and should have 200")]
    [InlineData("nist/SiRstv.txt", "group 5:", "# group 5:", "It has 4 groups, and should have 5")]
    [InlineData("nist/SmLs09.txt", "2001.1349262209505091", "2001.13492622", "2001.13492622 should have 20")]
    [InlineData("arb/GammaFunction.Log.txt", null, "", "It has 0 cases, and should have 1,000")]
    [InlineData("arb/GammaFunction.Log.txt", "1197074.8811825352032", "1197074.8811825352", "has 17")]
    [InlineData("arb/GammaFunction.RegularizedLower.txt", null, null, "Could not find")]
    [InlineData("gaussian-processes/1-input-6-readings.txt", "kernel: Linear\n", "# ", "")]
    [InlineData("python.txt", "row: Mean\n", "row: Median\n", "Mean")]
    [InlineData("python.txt", "checksum: ", "checksum: 0", "It was made for other cases")]
    public void Measure_WhenAFileIsDamaged_NamesIt(string file, string? text, string? damaged, string expected)
    {
        var thrown = Assert.Throws<AccuracyException>(() => MeasureWith(file, text, damaged));
        Assert.StartsWith($"The accuracy page cannot use the file accuracy/{file}. ", thrown.Message);
        Assert.Contains(expected, thrown.Message);
    }

    // the digits of the Python libraries are stored, so they would be about a case that is gone
    [Fact]
    public void Measure_WhenACaseChanges_AsksForNewNumbersOfThePythonLibraries()
    {
        var thrown = Assert.Throws<AccuracyException>(
            () => MeasureWith("nist/Lew.txt", "-213 ", "-214 "));
        Assert.Contains("accuracy/python.txt. It was made for other cases", thrown.Message);

        // Windows can end its lines in another way, and a comment changes no case
        MeasureWith("nist/Lew.txt", "\n", "\r\n");
        MeasureWith("nist/Lew.txt", "# ", "# Checked. ");
    }

    [Fact]
    public void Measure_ForEveryCheck_HasThePythonLibrariesFromTheBestOne()
    {
        Assert.All(Checks, check =>
        {
            // the rows against GPyTorch have the same cases as those against mpmath
            Assert.InRange(check.Python.Count, check.From.StartsWith("GPyTorch") ? 0 : 1, 3);
            Assert.Equal(
                check.Python.OrderByDescending(library => library.Worst).ThenByDescending(library => library.Typical),
                check.Python);
            Assert.All(check.Python, library =>
            {
                Assert.Matches(@"^[A-Za-z -]+ \d+\.\d+\.\d+( \((math|statistics)\))?$", library.Name);
                Assert.InRange(library.Worst, 0, library.Typical);
                Assert.InRange(library.Typical, 0, 16);
                Assert.Contains(check.Cases, one => one.Name == library.WorstCase);
                Assert.NotEmpty(library.Calls);
            });
        });
    }

    [Theory]
    [InlineData(9.95, 12.05, null)] // the page shows the same digits, so nothing is better
    [InlineData(10.0, 12.0, "SciPy does better than Covary in the worst case.")]
    [InlineData(9.9, 12.1, "SciPy does better than Covary in a typical case.")]
    [InlineData(10.0, 12.1, "SciPy does better than Covary in the worst case, and in a typical one.")]
    public void PythonWords_WhenALibraryDoesBetter_SaySo(double worst, double typical, string? expected)
    {
        var check = Check([9.9, 12, 13]) with
        {
            Python = [new("SciPy 1.18.1", worst, typical, "a set", "median(x)")],
        };

        Assert.Equal(expected, check.PythonWords);
        Assert.Null(check.AlsoWords);
        if (expected is not null) Assert.Contains(expected, Read(check));
    }

    [Fact]
    public void PythonWords_WhenSeveralDoBetter_NameThemAll()
    {
        PythonLibrary first = new("JAX 0.12.2", 15, 16, "a set", "f(x)");
        var last = first with { Name = "NumPy 2.5.5", Worst = 14 };
        var check = Check([9, 16, 16]) with
        {
            Python = [first, last],
            AlsoPython = ["Python 3.13.14 (math)", "SciPy 1.18.1"],
        };

        Assert.Equal("JAX, NumPy, Python (math) and SciPy do better than Covary in the worst case.", check.PythonWords);
        Assert.Equal("Python 3.13.14 (math) and SciPy 1.18.1 have the same digits as NumPy 2.5.5.", check.AlsoWords);

        // the others are only as good as the last
        Assert.Equal("JAX does better than Covary in the worst case.", (check with
        {
            Python = [first, last with { Worst = 9 }],
        }).PythonWords);
    }

    [Theory]
    [InlineData(new[] { 14.0, 9, 12 }, 9, 12)]
    [InlineData(new[] { 14.0, 9, 12, 13 }, 9, 12)] // 3 of the 4 reach 12, and only 2 reach 13
    public void Check_FromItsCases_HasTheWorstAndWhatHalfOfThemReach(double[] digits, double worst, double typical)
    {
        var check = Check(digits);

        Assert.Equal(worst, check.Worst.Digits);
        Assert.Equal(typical, check.Typical);
    }

    [Theory]
    [InlineData(14.28, "14.2")]
    [InlineData(8.09, "8.0")]
    [InlineData(16, "16.0")]
    public void Format_WhenThereAreMoreDecimals_RoundsDown(double digits, string expected) =>
        Assert.Equal(expected, AccuracyCheck.Format(digits));

    [Fact]
    public void Build_WithoutDrafts_ShowsEveryCheckWithTheWeakestOfAnAreaFirst()
    {
        var site = Build(TestSite.Accuracy, TestSite.Library);
        var page = TestSite.ReadPage(site, AccuracyPage.Address);

        foreach (var area in Checks.GroupBy(check => check.Area))
        {
            var rows = area.OrderBy(check => check.Worst.Digits).Select(check =>
                $"<strong>{AccuracyCheck.Format(check.Worst.Digits)}</strong>digits.*" +
                $"in the worst of {check.Cases.Count:N0} cases.*" +
                $"{AccuracyCheck.Format(check.Typical)} digits in a typical case.*" +
                Regex.Escape(check.Worst.Name.Replace("+", "&#x2B;")));

            Assert.Matches($"{area.Key}</a></h3>.*{string.Join(".*", rows)}", page);
        }

        Assert.Contains($"href=\"{AccuracyPage.Address}\"", site.Pages["/library/"]);
    }

    [Fact]
    public void Build_WhenTheMeasurementChanges_SaysNothingThatIsNoLongerTrue()
    {
        AccuracyCase best = new("the easy one", 16), low = new("f(0.5)", 7.31, Answer: "2.5", Limit: 9.99, Other: 3.25);

        var page = Read(Check([]) with { Cases = [best, low], Other = "SciPy" });
        Assert.Contains("<strong>7.3</strong>digits", page);
        Assert.Contains("Exact arithmetic on the same doubles reaches 9.9.<", page);
        Assert.Contains("The lowest is for<code>f(0.5)</code>, where the answer is about 2.5.", page);
        Assert.Contains("There, SciPy and NIST agree to 3.2 digits.", page);
        Assert.Contains("Covary loses digits here:", page);

        // as good as the data allows, in the digits that the page shows
        page = Read(Check([]) with { Cases = [best, low with { Limit = 7.38 }] });
        Assert.Contains("Exact arithmetic on the same doubles reaches no more.<", page);
        Assert.DoesNotContain("Covary loses digits here:", page);

        page = Read(Check([]) with { Cases = [best] });
        Assert.Contains("Every case has all 16 digits.", page);
        Assert.DoesNotContain("The lowest is for", page);
    }

    [Theory]
    [InlineData(true, false, "of Covary.")]
    [InlineData(true, true, "of Covary, with changes that are not committed.")]
    [InlineData(false, false, "of Covary, which is not on GitHub.")]
    public void Build_NamesTheSourceThatItMeasured(bool isPushed, bool hasChanges, string expected)
    {
        var commit = new string('a', 32) + "12345678";
        var report = TestSite.Accuracy with
        {
            Date = new DateOnly(2027, 1, 2),
            System = "Ubuntu 24.04.3 LTS (X64)",
            Version = new SourceVersion(commit, isPushed, hasChanges),
        };
        var page = TestSite.ReadPage(Build(report, Small), AccuracyPage.Address);

        Assert.Contains("2 January 2027</time>, with Ubuntu 24.04.3 LTS (X64),", page);
        Assert.Contains(expected, page);
        Assert.Contains("aaaaaaaa", page);

        // a link only to what a reader can open
        Assert.Equal(isPushed, page.Contains($"href=\"https://github.com/covary-dotnet/Covary/commit/{commit}\""));
    }

    [Fact]
    public void Write_ForPrograms_HasTheSameNumbers()
    {
        var text = TextPages.Write(TestSite.Library, TestSite.Accuracy)["/library/accuracy/index.md"];

        Assert.All(Checks, check => Assert.Contains(
            $"| {check.What} | {check.From} | {check.Cases.Count} | {AccuracyCheck.Format(check.Typical)} " +
            $"| {AccuracyCheck.Format(check.Worst.Digits)} |",
            text));

        // and the same explanations
        var page = TestSite.ReadPage(Build(TestSite.Accuracy, Small), AccuracyPage.Address);
        Assert.Contains(AccuracyChecks.Stored, WebUtility.HtmlDecode(page));
        Assert.Contains(AccuracyChecks.Stored, text);
        Assert.Contains(AccuracyChecks.Rounding, WebUtility.HtmlDecode(page));
        Assert.Contains(AccuracyChecks.Rounding, text);
        Assert.Contains(AccuracyChecks.PythonRule, WebUtility.HtmlDecode(page));
        Assert.Contains(AccuracyChecks.PythonRule, text);
        var variance = Checks.Single(check => check.What.StartsWith("One-way"));
        Assert.Contains($"{variance.Note} The lowest is for {variance.Worst.Name}. {variance.LimitWords}\n", text);
        Assert.All(Checks, check => Assert.All(check.Python, library => Assert.Contains(
            $"| {check.What} | {library.Name} | {AccuracyCheck.Format(library.Typical)} " +
            $"| {AccuracyCheck.Format(library.Worst)} |",
            text)));
        Assert.All(Checks, check => Assert.Contains(check.PythonWords ?? "", text));
    }

    [Fact]
    public void Page_WhenItExplainsDigits_HasTheRightNumbers()
    {
        var page = Read(Check([14]));

        Assert.Contains("<samp>0.09999999997671694</samp>", page);
        Assert.Equal(9.6, AgreeingDigits.Count(1000000.1 - 1000000, "0.1"), 0.05);
        Assert.Contains("only 9.6 digits agree", page);

        Assert.Equal(3.395, AgreeingDigits.Count(22.0 / 7, "3.14159265358979323846"), 0.001);
        Assert.Contains("That is about 3.4 digits", page);
        Assert.Equal(2484, Math.PI / (22.0 / 7 - Math.PI), 0.5);
        Assert.Contains("one part in 2,484", page);
    }

    // no text stands for the whole file, and no replacement for a file that is gone
    private static void MeasureWith(string file, string? text, string? replacement)
    {
        var folder = Directory.CreateTempSubdirectory("covary-accuracy");
        try
        {
            var source = Path.Combine(AppContext.BaseDirectory, "accuracy");
            foreach (var path in Directory.GetFiles(source, "*", SearchOption.AllDirectories))
            {
                var copy = Path.Combine(folder.FullName, Path.GetRelativePath(source, path));
                Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
                File.Copy(path, copy);
            }

            var target = Path.Combine(folder.FullName, file);
            var before = File.ReadAllText(target).ReplaceLineEndings("\n");
            if (replacement is null) File.Delete(target);
            else File.WriteAllText(target, text is null ? replacement : before.Replace(text, replacement));

            new AccuracyChecks(folder.FullName).Measure();
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static AccuracyCheck Check(double[] digits) => new(
        "Statistics", "Median", AccuracyChecks.Kinds[0], "NIST", "https://nist.gov",
        [.. digits.Select(count => new AccuracyCase("a set", count))]);

    private static string Read(AccuracyCheck check) => TestSite.ReadPage(
        Build(
            TestSite.Accuracy with { Checks = [.. AccuracyChecks.Kinds.Select(kind => check with { Kind = kind })] },
            Small),
        AccuracyPage.Address);

    private static SiteResult Build(AccuracyReport accuracy, IReadOnlyList<LibraryPackage> library)
    {
        (string, string)[] files = [("Index.md", "# Learn maths")];
        var content = new ContentFolder([new MarkdownFile("Index.md", "# Learn maths")]);

        return SiteBuilder.Build(content, TestSite.Compile(files), library, accuracy, withDrafts: false);
    }
}
