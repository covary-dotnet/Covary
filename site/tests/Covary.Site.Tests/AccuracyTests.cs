using System.Net;
using System.Text.Encodings.Web;
using System.Text.RegularExpressions;
using Covary.Numerics;
using Covary.Site.Pages;

namespace Covary.Site.Tests;

public class AccuracyTests
{
    private static readonly IReadOnlyList<AccuracyCheck> Checks = TestSite.Accuracy.Checks;

    // its second package gives the page a place for checks of statistics, and it is quicker to build than the real ones
    private static readonly LibraryPackage[] Small =
        [TestSite.Package, TestSite.Package with { Name = "Covary.Statistics" }];

    [Fact]
    public void Measure_ForEveryCheck_FitsThePage()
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
    }

    // a check that lost some of its cases could look better for it
    [Theory]
    [InlineData("Calculus", 27, 48, 15)]
    [InlineData("Algebra", 53)]
    [InlineData("Interpolation", 32, 17)]
    [InlineData("Optimisation", 22, 18)]
    [InlineData("Distributions", 2000, 6000, 5000)]
    [InlineData("Gaussian processes", 56, 56, 56)]
    [InlineData("Linear algebra", 36, 22, 30, 19)]
    [InlineData("Signals", 9)]
    [InlineData("Special functions", 4000, 2859, 2000, 6000, 4000, 5000, 4000)] // 141 answers are below 1e-300
    [InlineData("Statistics", 9, 9, 11)]
    public void Measure_ForAnArea_UsesAllOfItsCases(string area, params int[] cases) =>
        Assert.Equal(cases, Checks.Where(check => check.Area == area).Select(check => check.Cases.Count));

    [Fact]
    public void Ask_WhenCovaryHasNoAnswer_NamesTheProblem()
    {
        var thrown = Assert.Throws<AccuracyException>(
            () => AccuracyChecks.Ask("Ei(0)", () => throw new ArgumentException("x is 0")));
        Assert.Equal("The accuracy page has no result for Ei(0). Covary threw: x is 0", thrown.Message);

        thrown = Assert.Throws<AccuracyException>(() => AccuracyChecks.Ask("Ei(0)", () => [1, double.NaN]));
        Assert.Equal("The accuracy page has no result for Ei(0). Covary gave 1, NaN", thrown.Message);
    }

    [Fact]
    public void ExpectRefusal_UnlessCovaryRefuses_NamesTheProblem()
    {
        var refused = AccuracyChecks.ExpectRefusal(
            "a hard one", "it is hard", () => throw new CalculationException("no"));
        Assert.Equal(("a hard one", "it is hard"), (refused.Name, refused.Refusal));

        // Covary answers it now, so its digits have to count
        var thrown = Assert.Throws<AccuracyException>(
            () => AccuracyChecks.ExpectRefusal("a hard one", "it is hard", () => [1, 2]));
        Assert.StartsWith(
            "The accuracy page says that Covary refuses a hard one, and it gave 1, 2.", thrown.Message);

        // a mistake in the check is not a refusal
        thrown = Assert.Throws<AccuracyException>(
            () => AccuracyChecks.ExpectRefusal("a hard one", "it is hard", () => throw new ArgumentException("no")));
        Assert.Equal("The accuracy page has no result for a hard one. Covary threw: no", thrown.Message);

        // and a refusal that no check names stops the build
        Assert.Throws<AccuracyException>(
            () => AccuracyChecks.Ask("a hard one", () => throw new CalculationException("no")));
    }

    [Fact]
    public void Check_WithARefusedCase_CountsItAsTheLowestButNotAsTheWorst()
    {
        var check = Check([9, 12, 14, 16]) with { HighestTypical = 12 };
        Assert.Equal((null, null), (check.RefusedCount, check.RefusedWords));
        var report = TestSite.Accuracy with { Checks = [check] };
        Assert.NotNull(report.PythonWords);

        check = check with { Cases = [.. check.Cases, .. Enumerable.Range(1, 3).Select(
            i => AccuracyCase.Refused($"set {i}", "it is hard"))] };
        Assert.Equal(9, check.Worst.Digits);
        Assert.Equal(9, check.Typical); // 4 of the 7 reach 9, and only 3 reach 12
        Assert.Null((report with { Checks = [check] }).PythonWords);
    }

    [Fact]
    public void Build_WhenCovaryRefusesACase_SaysWhichAndWhy()
    {
        var check = Check([16, 16]);
        check = check with { Cases = [.. check.Cases, AccuracyCase.Refused("the hard one", "it is hard")] };

        var page = Read(check);
        Assert.Contains("Covary<span>refuses 1 of 3</span></th><td><span><span>16.0</span>", page);
        Assert.Contains("Covary refuses the hard one, because it is hard. Every other case has all 16 digits.", page);

        var text = TextPages.Write(Small, TestSite.Accuracy with { Checks = [check] })["/library/accuracy/index.md"];
        Assert.Contains("Covary refuses the hard one, because it is hard.", text);
    }

    [Fact]
    public void CountEigenvalues_WhenOnlyOnePartIsOff_ComparesItWithTheWholeSize()
    {
        // 3 + 4i has the size 5, and 0.05 is a hundredth of that. The order is no error
        var digits = AccuracyChecks.CountEigenvalues([1, 0, 3, 4.05], ["3", "1"], ["4", "0"]);

        Assert.Equal(2, digits, 1e-9);
    }

    // each of these would leave out cases or change a number, and the page would still look right
    [Theory]
    [InlineData("nist/Lew.txt", "-213 ", "", "It has 199 values, and should have 200")]
    [InlineData("nist/SiRstv.txt", "group 5:", "# group 5:", "It has 4 groups, and should have 5")]
    [InlineData("nist/SmLs09.txt", "2001.1349262209505091", "2001.13492622", "2001.13492622 should have 20")]
    [InlineData("arb/GammaFunction.Log.txt", null, "", "It has 0 cases, and should have 1,000")]
    [InlineData("arb/GammaFunction.Log.txt", "1197074.8811825352032", "1197074.8811825352", "has 17")]
    [InlineData("arb/GammaFunction.RegularizedLower.txt", null, null, "Could not find")]
    [InlineData("calculus/integrals.txt", "log(x) from 0 to 1: ", "# ", "It has 26 integrals, and should have 27")]
    [InlineData("algebra/polynomials.txt", "real parts: 1.00", "real parts: 1.0", "should have 20")]
    [InlineData("gaussian-processes/1-input-6-readings.txt", "kernel: Linear\n", "# ", "")]
    [InlineData("linear-algebra/least-squares.txt", "about: a line and two switches", "# ", "")]
    [InlineData("python/statistics.txt", "row: Mean\n", "row: Median\n", "Mean")]
    [InlineData("python/signals.txt", "highest typical: 1", "# ", "It has no highest typical for Autocorrelation")]
    [InlineData("python/signals.txt", "checksum: ", "checksum: 0", "It was made for other cases")]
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
        Assert.Contains("accuracy/python/signals.txt. It was made for other cases", thrown.Message);

        // Windows can end its lines in another way, and a comment changes no case
        MeasureWith("nist/Lew.txt", "\n", "\r\n");
        MeasureWith("nist/Lew.txt", "# ", "# Checked. ");

        // macOS puts this file into every folder that somebody opens
        MeasureWith("nist/.DS_Store", null, "not a case");
    }

    [Fact]
    public void Measure_ForEveryCheck_HasThePythonLibrariesFromTheBestOne()
    {
        // what a reader cannot see must not decide the order, so equal digits on the page go by name
        static double Shown(double digits) => double.Parse(AccuracyCheck.Format(digits));

        Assert.All(Checks, check =>
        {
            Assert.InRange(check.Python.Count, 1, 3);
            Assert.InRange(check.HighestTypical!.Value, check.Python.Max(library => library.Typical), 16);
            Assert.Equal(
                check.Python
                    .OrderByDescending(library => Shown(library.Worst))
                    .ThenByDescending(library => Shown(library.Typical))
                    .ThenBy(library => library.Name, StringComparer.OrdinalIgnoreCase),
                check.Python);
            Assert.All(check.Python, library =>
            {
                Assert.Matches(@"^[A-Za-z -]+ \d+\.\d+\.\d+( \((math|statistics)\))?$", library.Name);
                Assert.InRange(library.Worst, 0, library.Typical);
                Assert.InRange(library.Typical, 0, 16);
                Assert.NotEmpty(library.Calls);
            });
        });
    }

    [Fact]
    public void Build_ForEveryCheck_HasATableWithCovaryAndThenThePythonLibraries()
    {
        var tables = ReadTables(TestSite.ReadPage(Build(TestSite.Accuracy, TestSite.Library), AccuracyPage.Address));

        Assert.Equal(Checks.Select(check => check.What).Order(), tables.Keys.Order());
        Assert.All(Checks, check => Assert.Equal(
            [
                "Library | Worst | Typical",
                Join($"Covary{check.RefusedCount}", check.Worst.Digits, check.Typical),
                .. check.Python.Select(library => Join(library.Name, library.Worst, library.Typical)),
            ],
            tables[check.What]));

        static string Join(string name, double worst, double typical) =>
            $"{name} | {AccuracyCheck.Format(worst)} | {AccuracyCheck.Format(typical)}";
    }

    [Fact]
    public void Write_ForPrograms_NamesTheWorstCaseOfALibrary()
    {
        // the number counts erf first, and then the 1,000 cases of erfc
        var folder = Path.Combine(AppContext.BaseDirectory, "accuracy");
        var python = File.ReadAllText(Path.Combine(folder, "python/special-functions.txt"));
        var row = python.Split("row: Error functions")[1];
        var number = int.Parse(Regex.Match(row, @"PyTorch \S+: \S+ \S+ (\d+)").Groups[1].Value);
        var file = Path.Combine(folder, $"arb/ErrorFunction.{(number > 1000 ? "Erfc" : "Erf")}.txt");
        var x = File.ReadLines(file).Where(line => line[0] != '#').ElementAt((number - 1) % 1000).Split(' ')[0];

        var text = TextPages.Write(TestSite.Library, TestSite.Accuracy)["/library/accuracy/index.md"];
        Assert.Matches(@$"Error functions.* \| PyTorch .*`ErrorFunction\.Erfc?\({Regex.Escape(x)}\)`", text);

        // the last of the nine sets
        Assert.Matches(@"Standard deviation \| NumPy .* \| 1,001 values such as 10000000\.2, made", text);
    }

    [Theory]
    [InlineData(14.98, true)]
    [InlineData(15.0, false)] // the file has two decimals, rounded down, so this can be 15.009
    public void Build_WhenATypicalCaseIsWithinADigitOfTheBestLibrary_SaysSo(double typical, bool expected)
    {
        const string Words =
            "In a typical case, Covary is within one digit of the best Python library in every table below.";
        PythonLibrary library = new("SciPy 1.18.1", 9, 13, "a set", "f(x)");
        var near = Check([1, 14, 16]) with { Python = [library], HighestTypical = 13 };

        // one check is enough to break it, by a library that its table leaves out, and a check without a library is not
        var report = TestSite.Accuracy with { Checks = [Check([2]), near, near with { HighestTypical = typical }] };

        Assert.Equal(expected, TestSite.ReadPage(Build(report, Small), AccuracyPage.Address).Contains(Words));
        Assert.Equal(expected, TextPages.Write(Small, report)["/library/accuracy/index.md"].Contains(Words));
    }

    [Fact]
    public void Build_NamesTheAreasThatHaveNoResultYet()
    {
        var page = TestSite.ReadPage(Build(TestSite.Accuracy, TestSite.Library), AccuracyPage.Address);
        var areas = AccuracyPage.ReadAreas(TestSite.Library).Select(area => area.Name).ToList();
        Assert.All(AccuracyPage.NothingToMeasure, area => Assert.Contains(area, areas));

        var missing = areas.Except(AccuracyPage.NothingToMeasure).Except(Checks.Select(check => check.Area)).ToList();
        var words = $"These parts of the library have no result here yet: {string.Join(", ", missing)}.";
        Assert.Equal(missing.Count > 0, page.Contains(words));

        // once each has one, the list goes
        var all = TestSite.Accuracy with { Checks = [.. areas.Select(area => Check([14]) with { Area = area })] };
        page = TestSite.ReadPage(Build(all, TestSite.Library), AccuracyPage.Address);
        Assert.DoesNotContain("no result here yet", page);
    }

    [Fact]
    public void Page_WhenThereIsMoreToSayAboutTheLibraries_HasItUnderTheTable()
    {
        PythonLibrary first = new("JAX 0.12.2", 15, 16, "a set", "f(x)");
        var page = Read(Check([14]) with
        {
            Python = [first, first with { Name = "NumPy 2.5.5" }],
            AlsoPython = ["Python 3.13.14 (math)", "SciPy 1.18.1"],
            PythonNote = "JAX does well.",
        });

        Assert.Contains(
            "</table><p>The same digits as NumPy 2.5.5: Python 3.13.14 (math), SciPy 1.18.1.</p><p>JAX does well.</p>",
            page);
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
                $"<p>{Regex.Escape(check.What)}</p><p>{check.Kind}:<a href=\"{Regex.Escape(check.Url)}\">.*" +
                $"{check.Cases.Count:N0} cases\\..*{Regex.Escape(NameWorst(check))}.*" +
                $"Covary(<span>{check.RefusedCount}</span>)?</th>" +
                $"<td><span><span>{AccuracyCheck.Format(check.Worst.Digits)}<.*" +
                $"<td>{AccuracyCheck.Format(check.Typical)}</td>");

            Assert.Matches($"{area.Key}</a></h3>.*{string.Join(".*", rows)}", page);
        }

        Assert.Contains($"href=\"{AccuracyPage.Address}\"", site.Pages["/library/"]);

        static string NameWorst(AccuracyCheck check) => check.Worst.Digits == AgreeingDigits.Most
            ? check.NothingLost
            : HtmlEncoder.Default.Encode(check.Worst.Name);
    }

    [Fact]
    public void Build_WhenTheMeasurementChanges_SaysNothingThatIsNoLongerTrue()
    {
        AccuracyCase best = new("the easy one", 16), low = new("f(0.5)", 7.31, Answer: "2.5", Limit: 9.99);

        var page = Read(Check([]) with { Cases = [best, low] });
        Assert.Contains("Covary</th><td><span><span>7.3</span>", page);
        Assert.Contains("<p>2 cases.", page);
        Assert.Contains("Exact arithmetic on the same doubles reaches 9.9.<", page);
        Assert.Contains("The lowest is for<code>f(0.5)</code>, where the answer is about 2.5.", page);

        // as good as the data allows, in the digits that the page shows
        page = Read(Check([]) with { Cases = [best, low with { Limit = 7.38 }] });
        Assert.Contains("Exact arithmetic on the same doubles reaches no more.<", page);

        var everyDigit = Check([]) with { Cases = [best] };
        var text = TextPages.Write(Small, TestSite.Accuracy with { Checks = [everyDigit] });
        Assert.Contains("Every case has all 16 digits.", text["/library/accuracy/index.md"]);
        Assert.DoesNotContain("The lowest is for", text["/library/accuracy/index.md"]);

        page = Read(everyDigit);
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
        var page = WebUtility.HtmlDecode(TestSite.ReadPage(Build(TestSite.Accuracy, Small), AccuracyPage.Address));
        string[] explanations =
        [
            AccuracyChecks.Introduction, AccuracyChecks.Meaning, AccuracyChecks.PythonRule, AccuracyChecks.Computers,
            AccuracyChecks.OwnFormulas, AccuracyChecks.WithoutDigits,
        ];
        Assert.All(explanations, words =>
        {
            Assert.Contains(words, page);
            Assert.Contains(words, text);
        });
        Assert.Contains(AccuracyChecks.References, text);
        Assert.Contains($"href=\"{AccuracyPage.Address}index.md\"", page);
        var variance = Checks.Single(check => check.What.StartsWith("One-way"));
        Assert.Contains($"{variance.Note} The lowest is for {variance.Worst.Name}. {variance.LimitWords}\n", text);
        Assert.All(Checks, check => Assert.All(check.Python, library => Assert.Contains(
            $"| {check.What} | {library.Name} | {AccuracyCheck.Format(library.Typical)} " +
            $"| {AccuracyCheck.Format(library.Worst)} |",
            text)));
        Assert.All(Checks, check => Assert.Contains(check.AlsoWords ?? "", text));
        Assert.All(Checks, check => Assert.Contains(check.PythonNote ?? "", text));
    }

    [Fact]
    public void Page_WhenItExplainsDigits_HasTheRightNumbers()
    {
        var page = Read(Check([14]));

        Assert.Equal(3.395, AgreeingDigits.Count(22.0 / 7, "3.14159265358979323846"), 0.001);
        Assert.Contains("that is about 3.4 digits", page);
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
            foreach (var path in Directory.GetFiles(source, "*.txt", SearchOption.AllDirectories))
            {
                var copy = Path.Combine(folder.FullName, Path.GetRelativePath(source, path));
                Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
                File.Copy(path, copy);
            }

            var target = Path.Combine(folder.FullName, file);
            if (replacement is null) File.Delete(target);
            else if (text is null) File.WriteAllText(target, replacement);
            else
            {
                var before = File.ReadAllText(target).ReplaceLineEndings("\n");
                File.WriteAllText(target, before.Replace(text, replacement));
            }

            new AccuracyChecks(folder.FullName).Measure();
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static AccuracyCheck Check(double[] digits) => new(
        "Statistics", "Median", "Certified values", "NIST", "https://nist.gov",
        [.. digits.Select(count => new AccuracyCase("a set", count))]);

    private static string Read(AccuracyCheck check) => TestSite.ReadPage(
        Build(
            TestSite.Accuracy with { Checks = [check] },
            Small),
        AccuracyPage.Address);

    /// <summary>The rows of every table, as Covary | 12.6 | 14.9, under the name of its check.</summary>
    private static Dictionary<string, List<string>> ReadTables(string page) => Regex
        .Matches(page, "<li><div><p>(.*?)</p>.*?<table>(.*?)</table>")
        .ToDictionary(
            table => WebUtility.HtmlDecode(table.Groups[1].Value),
            table => Regex.Matches(table.Groups[2].Value, "<tr>(.*?)</tr>").Select(row => string.Join(
                " | ",
                Regex.Matches(row.Groups[1].Value, "<t[hd][^>]*>(.*?)</t[hd]>")
                    .Select(cell => Regex.Replace(cell.Groups[1].Value, "<[^>]*>", "")))).ToList());

    private static SiteResult Build(AccuracyReport accuracy, IReadOnlyList<LibraryPackage> library)
    {
        (string, string)[] files = [("Index.md", "# Learn maths")];
        var content = new ContentFolder([new MarkdownFile("Index.md", "# Learn maths")]);

        return SiteBuilder.Build(content, TestSite.Compile(files), library, accuracy, withDrafts: false);
    }
}
