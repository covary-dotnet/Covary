using System.Net;
using System.Text.Encodings.Web;
using System.Text.RegularExpressions;
using Covary.Numerics;
using Covary.Site.Build;
using Covary.Site.Docs;
using Covary.Site.Docs.Accuracy;
using Covary.Site.Docs.Library;
using Covary.Site.Learn;
using Covary.Site.Shared;
using Covary.Site.Shared.Prose;

namespace Covary.Site.Tests.Docs.Accuracy;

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
    [InlineData("Regression", 11, 54, 20)]
    [InlineData("Signals", 9)]
    [InlineData("Special functions", 4000, 2859, 2000, 6000, 4000, 5000, 4000)] // 141 answers are below 1e-300
    [InlineData("Statistics", 9, 9, 11)]
    [InlineData("Time series", 10, 10, 12)]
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
        var check = Check([9, 12, 14, 16]) with { Others = [new("SciPy 1.18.1", 9, 12, "a set", 0, "f(x)")] };
        Assert.Equal((null, null), (check.RefusedCount, check.RefusedWords));
        var report = TestSite.Accuracy with { Checks = [check] };
        Assert.NotNull(report.ComparedWords);

        var refused = Enumerable.Range(1, 3).Select(i => AccuracyCase.Refused($"set {i}", "it is hard"));
        check = check with { Cases = [.. check.Cases, .. refused] };
        Assert.Equal(9, check.Worst.Digits);
        Assert.Equal(9, check.Typical); // 4 of the 7 reach 9, and only 3 reach 12
        Assert.Null((report with { Checks = [check] }).ComparedWords);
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
    [InlineData("nist/regression/Longley.txt", null, "", "")]
    [InlineData("nist/regression/BoxBOD.txt", "  b2 = ", "  c2 = ", "It has 1 parameters, and should have 2")]
    [InlineData("time-series/kalman.txt", "name: a level\n", "# ", "")]
    [InlineData("libraries/statistics.txt", "row: Mean\n", "row: Median\n", "Mean")]
    [InlineData("libraries/signals.txt", "checksum: ", "checksum: 0", "It was made for other cases")]
    public void Measure_WhenAFileIsDamaged_NamesIt(string file, string? text, string? damaged, string expected)
    {
        var thrown = Assert.Throws<AccuracyException>(() => MeasureWith(file, text, damaged));
        Assert.StartsWith($"The accuracy page cannot use the file Docs/Accuracy/cases/{file}. ", thrown.Message);
        Assert.Contains(expected, thrown.Message);
    }

    // the digits of the libraries are stored, so they would be about a case that is gone
    [Fact]
    public void Measure_WhenACaseChanges_AsksForNewNumbersOfTheLibraries()
    {
        var thrown = Assert.Throws<AccuracyException>(
            () => MeasureWith("nist/Lew.txt", "-213 ", "-214 "));
        Assert.Contains("Docs/Accuracy/cases/libraries/signals.txt. It was made for other cases", thrown.Message);

        // Windows can end its lines in another way, and a comment changes no case
        MeasureWith("nist/Lew.txt", "\n", "\r\n");
        MeasureWith("nist/Lew.txt", "# ", "# Checked. ");

        // macOS puts this file into every folder that somebody opens
        MeasureWith("nist/.DS_Store", null, "not a case");
    }

    [Fact]
    public void Measure_ForEveryCheck_HasTheLibrariesFromTheBestOne()
    {
        // what a reader cannot see must not decide the order, so equal digits on the page go by name
        static double Shown(double digits) => double.Parse(AccuracyCheck.Format(digits));

        Assert.All(Checks, check =>
        {
            Assert.NotEmpty(check.Others);
            Assert.Equal(
                check.Others
                    .OrderBy(library => library.Missing > 0)
                    .ThenByDescending(library => Shown(library.Worst))
                    .ThenByDescending(library => Shown(library.Typical))
                    .ThenBy(library => library.Name, StringComparer.OrdinalIgnoreCase),
                check.Others);
            Assert.All(check.Others, library =>
            {
                Assert.Matches(@"^[A-Za-z -]+ \d+\.\d+\.\d+( \((math|statistics|math, statistics)\))?$", library.Name);
                Assert.InRange(library.Worst, 0, library.Typical);
                Assert.InRange(library.Typical, 0, 16);
                Assert.InRange(library.Missing, 0, check.Cases.Count - 1);
                Assert.NotEmpty(library.Calls);

                // a number that speaks badly of somebody else needs a reason
                if (library.Worst < 5) Assert.NotNull(library.Note ?? check.OthersNote);
            });
        });
    }

    [Fact]
    public void Build_ForEveryCheck_HasATableWithCovaryAndThenTheLibraries()
    {
        var tables = ReadTables(TestSite.ReadPage(Build(TestSite.Accuracy, TestSite.Library), Addresses.Accuracy));

        Assert.Equal(Checks.Select(check => check.What).Order(), tables.Keys.Order());
        Assert.All(Checks, check =>
        {
            const string Head = "Library | Worst | Typical";
            var best = check.Others.Where(library => library.Missing == 0).Take(3).ToList();
            var rest = check.Others.Except(best).ToList();
            List<string> expected =
            [
                Head,
                Join($"Covary {check.RefusedCount}".TrimEnd(), check.Worst.Digits, check.Typical),
                .. best.Select(Describe),
            ];
            if (rest.Count > 0) expected.AddRange([Head, .. rest.Select(Describe)]);

            Assert.Equal(expected, tables[check.What]);

            string Describe(OtherLibrary library)
            {
                var missing = $" no answer for {library.Missing:N0} of {check.Cases.Count:N0}";
                return Join(library.Name + (library.Missing > 0 ? missing : ""), library.Worst, library.Typical);
            }
        });

        static string Join(string name, double worst, double typical) =>
            $"{name} | {AccuracyCheck.Format(worst)} | {AccuracyCheck.Format(typical)}";
    }

    [Fact]
    public void Write_ForPrograms_NamesTheWorstCaseOfALibrary()
    {
        // the number counts erf first, and then the 1,000 cases of erfc
        var folder = Path.Combine(AppContext.BaseDirectory, "accuracy");
        var stored = File.ReadAllText(Path.Combine(folder, "libraries/special-functions.txt"));
        var row = stored.Split("row: Error functions")[1];
        var number = int.Parse(Regex.Match(row, @"PyTorch \S+: \S+ \S+ (\d+)").Groups[1].Value);
        var file = Path.Combine(folder, $"arb/ErrorFunction.{(number > 1000 ? "Erfc" : "Erf")}.txt");
        var x = File.ReadLines(file).Where(line => line[0] != '#').ElementAt((number - 1) % 1000).Split(' ')[0];

        var text = TextPages.Write(TestSite.Library, TestSite.Accuracy)["/library/accuracy/index.md"];
        Assert.Matches(@$"Error functions.* \| PyTorch .*`ErrorFunction\.Erfc?\({Regex.Escape(x)}\)`", text);

        // the last of the nine sets
        Assert.Matches(@"Standard deviation \| NumPy .* \| 1,001 values such as 10000000\.2, made", text);
    }

    // two tables with a library, where Covary has 14.5 digits in a typical case, and one table without a library
    [Theory]
    [InlineData(14.59, 14.5, "Near Ahead")] // the page shows 14.5 for both
    [InlineData(15.49, 14.5, "Near")] // half of the tables is not more than half
    [InlineData(15.5, 14.5, "")] // the file has two decimals, rounded down, so this can be 15.509
    [InlineData(15.5, 15.5, "")]
    public void Build_ForATypicalCase_SaysOnlyWhatIsTrue(double first, double second, string expected) =>
        AssertWords(expected, [Check([2]), CheckBeside(first), CheckBeside(second)]);

    [Fact]
    public void Build_WhenOneOfManyTablesIsFarBehind_StillSaysThatMostAreNot() =>
        AssertWords("Ahead", [CheckBeside(16), CheckBeside(13), CheckBeside(14.5)]);

    [Fact]
    public void Build_WhenALibraryThatMissesCasesIsBetter_CountsIt()
    {
        var check = CheckBeside(14);
        var better = check.Others[0] with { Name = "JAX 0.12.2", Typical = 15, Missing = 1 };

        AssertWords("Near", [check with { Others = [check.Others[0], better] }]);
    }

    private static AccuracyCheck CheckBeside(double typical) =>
        Check([1, 14.5, 16]) with { Others = [new("SciPy 1.18.1", 9, typical, "a set", 0, "f(x)")] };

    private static void AssertWords(string expected, IReadOnlyList<AccuracyCheck> checks)
    {
        const string Near =
            "In a typical case, Covary is within one digit of the best library in every table below.";
        var words = expected switch
        {
            "Near Ahead" => $"{Near} In more than half of them it matches or beats every library tested.",
            "Near" => Near,
            "Ahead" => "In a typical case, Covary matches or beats every library tested in more than half of the " +
                       "tables below.",
            _ => "",
        };
        var report = TestSite.Accuracy with { Checks = checks };
        var opening = $"{AccuracyChecks.Introduction} {words}".TrimEnd();

        Assert.Contains($"<p>{opening}</p>", WebUtility.HtmlDecode(
            TestSite.ReadPage(Build(report, Small), Addresses.Accuracy)));
        var text = TextPages.Write(Small, report)["/library/accuracy/index.md"].ReplaceLineEndings("\n");
        Assert.Contains($"\n{opening}\n", text.Replace(" \n", "\n"));
    }

    [Fact]
    public void Build_NamesTheAreasThatHaveNoResultYet()
    {
        var page = TestSite.ReadPage(Build(TestSite.Accuracy, TestSite.Library), Addresses.Accuracy);
        var areas = AccuracyPage.ReadAreas(TestSite.Library).Select(area => area.Name).ToList();
        Assert.All(AccuracyPage.NothingToMeasure, area => Assert.Contains(area, areas));

        var missing = areas.Except(AccuracyPage.NothingToMeasure).Except(Checks.Select(check => check.Area)).ToList();
        var words = $"These parts of the library have no result here yet: {string.Join(", ", missing)}.";
        Assert.Equal(missing.Count > 0, page.Contains(words));

        // once each has one, the list goes
        var all = TestSite.Accuracy with { Checks = [.. areas.Select(area => Check([14]) with { Area = area })] };
        page = TestSite.ReadPage(Build(all, TestSite.Library), Addresses.Accuracy);
        Assert.DoesNotContain("no result here yet", page);
    }

    [Fact]
    public void Page_WhenThereAreMoreThanThreeLibraries_HasTheRestOnDemand()
    {
        OtherLibrary first = new("JAX 0.12.2", 15, 16, "a set", 0, "f(x)");
        var second = first with { Name = "NumPy 2.5.5", Note = "NumPy does well." };
        var third = first with { Name = "pandas 3.1.2" };
        var fourth = first with { Name = "SciPy 1.18.1", Note = "SciPy does not." };

        Assert.DoesNotContain("Show all", Read(Check([14]) with { Others = [first, second, third] }));
        Assert.Contains("Show all 1 library<", Read(Check([14]) with { Others = [first with { Missing = 1 }] }));

        // each note is under the table with its library
        var page = Read(Check([14]) with { Others = [first, second, third, fourth] });
        Assert.Matches(
            "pandas 3.1.2</th>.*</table><p>NumPy does well.</p><details>.*Show all 4 libraries<.*" +
            "SciPy 1.18.1</th>.*</table><p>SciPy does not.</p></details>",
            page);

        // one for all of them comes once
        page = Read(Check([14]) with { Others = [first, fourth], OthersNote = "The data is hard." });
        Assert.Contains("</table><p>SciPy does not.</p><p>The data is hard.</p>", page);
    }

    [Fact]
    public void Build_NamesTheFixedListOfLibrariesOnceBelowTheTables()
    {
        // chosen by their downloads, so one that does well is no reason to add it
        string[] chosen =
        [
            "NumPy", "SciPy", "scikit-learn", "statsmodels", "PyTorch", "JAX", "TensorFlow", "TensorFlow Probability",
            "HiGHS", "CVXPY", "CVXOPT", "DAQP", "autograd", "lmfit", "filterpy", "GPyTorch", "GPy",
        ];
        var words = TestSite.Accuracy.LibraryChoiceWords!;
        var named = Regex.Match(words, "libraries: (.*?)\\.").Groups[1].Value.Split([", ", " and "], default);
        Assert.Equal(chosen.Order(), named.Order());
        Assert.Contains("We also ask plain R", words);
        Assert.Contains(Checks, check => check.Others.Any(library => library.Name.StartsWith("R ")));

        var page = TestSite.ReadPage(Build(TestSite.Accuracy, TestSite.Library), Addresses.Accuracy);
        Assert.Equal(2, page.Split(words).Length);
        Assert.True(page.IndexOf(words) > page.LastIndexOf("</table>"));
        Assert.Contains(words, TextPages.Write(Small, TestSite.Accuracy)["/library/accuracy/index.md"]);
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
        var page = TestSite.ReadPage(site, Addresses.Accuracy);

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

        Assert.Contains($"href=\"{Addresses.Accuracy}\"", site.Pages["/library/"]);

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
        var page = TestSite.ReadPage(Build(report, Small), Addresses.Accuracy);

        Assert.Contains("2 January 2027</time>, with Ubuntu 24.04.3 LTS (X64),", page);
        Assert.Contains(expected, page);
        Assert.Contains("aaaaaaaa", page);

        // a link only to what a reader can open
        Assert.Equal(isPushed, page.Contains($"href=\"https://github.com/covary-org/Covary/commit/{commit}\""));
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
        var page = WebUtility.HtmlDecode(TestSite.ReadPage(Build(TestSite.Accuracy, Small), Addresses.Accuracy));
        string[] explanations =
        [
            AccuracyChecks.Introduction, AccuracyChecks.Meaning, AccuracyChecks.LibraryRule, AccuracyChecks.Computers,
            AccuracyChecks.OwnFormulas, AccuracyChecks.WithoutDigits, AccuracyChecks.Minimisers,
        ];
        Assert.All(explanations, words =>
        {
            Assert.Contains(words, page);
            Assert.Contains(words, text);
        });
        Assert.Contains(AccuracyChecks.References, text);
        Assert.Contains($"href=\"{Addresses.Accuracy}index.md\"", page);
        var variance = Checks.Single(check => check.What.StartsWith("One-way"));
        Assert.Contains($"{variance.Note} The lowest is for {variance.Worst.Name}. {variance.LimitWords}\n", text);
        Assert.All(Checks, check => Assert.All(check.Others, library => Assert.Contains(
            $"| {check.What} | {library.Name} | {AccuracyCheck.Format(library.Typical)} " +
            $"| {AccuracyCheck.Format(library.Worst)} | {(check.Worst.Answer is null ? "" : "`")}{library.WorstCase}" +
            $"{(check.Worst.Answer is null ? "" : "`")} | {library.Missing} | `{library.Calls.Replace("|", @"\|")}` |",
            text)));
        Assert.All(
            Checks.SelectMany(check => check.Others),
            library => Assert.Contains(library.Note ?? "", text));
        Assert.All(Checks, check => Assert.Contains(check.OthersNote ?? "", text));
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
        Addresses.Accuracy);

    /// <summary>The rows of every table, as Covary | 12.6 | 14.9, under the name of its check.</summary>
    private static Dictionary<string, List<string>> ReadTables(string page) => Regex
        .Matches(page, "<li><div><p>(.*?)</p>(.*?)</li>")
        .ToDictionary(
            table => WebUtility.HtmlDecode(table.Groups[1].Value),
            table => Regex.Matches(table.Groups[2].Value, "<tr>(.*?)</tr>").Select(row => string.Join(
                " | ",
                Regex.Matches(row.Groups[1].Value, "<t[hd][^>]*>(.*?)</t[hd]>")
                    .Select(cell => Regex.Replace(cell.Groups[1].Value, "(<[^>]*>)+", " ").Trim()))).ToList());

    private static SiteResult Build(AccuracyReport accuracy, IReadOnlyList<LibraryPackage> library)
    {
        (string, string)[] files = [("Index.md", "# Learn maths")];
        var content = new ContentFolder([new MarkdownFile("Index.md", "# Learn maths")]);

        return SiteBuilder.Build(content, TestSite.Compile(files), library, accuracy, withDrafts: false);
    }
}
