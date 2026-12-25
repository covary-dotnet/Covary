using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Covary.Numerics;

namespace Covary.Site;

/// <summary>
/// Asks Covary every problem in the accuracy folder, and counts the digits that agree with the answers there. Each file
/// says where its answers come from. Each area of the library has a part of this class, in a file of its own.
/// </summary>
/// <param name="folder">Where the files are.</param>
public sealed partial class AccuracyChecks(string folder)
{
    public const string Introduction =
        "We check Covary's answers against certified values and calculations with many more digits, and count the " +
        "digits that agree, up to the 16 that a double can show.";

    public const string Meaning = "Typical is the middle one of all the cases, and worst is the lowest.";

    /// <summary>How the Python libraries of a row are chosen.</summary>
    public const string PythonRule =
        "Under Covary are the Python libraries that do best on the same cases, up to three. The best has the most " +
        "digits in its worst case. A library is here only if it answers every case.";

    /// <summary>Why the numbers of a library and those of Covary can differ without a fault in either.</summary>
    public const string Computers =
        "The Python libraries ran in December 2026, on a Mac with Apple silicon. Another computer can change the " +
        "worst case of a Gaussian process by a digit or more, and that of a badly conditioned matrix by two or more.";

    public const string OwnFormulas =
        "For distributions and Gaussian processes we wrote the calculation in Arb and mpmath ourselves. It shows " +
        "that we round well, and less about whether the formula is right.";

    public const string WithoutDigits =
        "Fractions and whole numbers are exact until you turn them into a double. Random draws are tested in " +
        "another way, and so is Bayesian optimisation, where the next point to try has no single right answer. So " +
        "they are not here.";

    /// <summary>Where the right answers are from.</summary>
    public const string References =
        "The data and certified values of NIST are from its Standard Reference Database 140, at " +
        "https://www.itl.nist.gov/div898/strd/. The other right answers are from Arb (FLINT 3.6.0) and mpmath 1.3.0, " +
        "with 40 digits or more.";

    private const string Certified = "Certified values";
    private const string ManyDigits = "Many digits";
    private const string Samples = "https://www.itl.nist.gov/div898/strd/univ/homepage.html";
    private const string Tables = "https://www.itl.nist.gov/div898/strd/anova/anova.html";

    /// <summary>The lines of the case files that the area at hand has read, by their names.</summary>
    private readonly SortedDictionary<string, string[]> _cases = new(StringComparer.Ordinal);

    /// <exception cref="AccuracyException">Covary has no answer, or a file is missing or damaged.</exception>
    public IReadOnlyList<AccuracyCheck> Measure() =>
    [
        .. MeasureArea("calculus", CheckCalculus),
        .. MeasureArea("algebra", CheckAlgebra),
        .. MeasureArea("interpolation", CheckInterpolation),
        .. MeasureArea("optimisation", CheckOptimisation),
        .. MeasureArea("distributions", CheckDistributions),
        .. MeasureArea("gaussian-processes", CheckGaussianProcesses),
        .. MeasureArea("linear-algebra", CheckLinearAlgebra),
        .. MeasureArea("signals", CheckSignals),
        .. MeasureArea("special-functions", CheckSpecialFunctions),
        .. MeasureArea("statistics", CheckStatistics),
    ];

    /// <summary>
    /// The checks of an area, each with what the Python libraries reach on the same cases. Those digits are stored, so
    /// the file has a checksum of the cases that the area just read.
    /// </summary>
    private List<AccuracyCheck> MeasureArea(string name, Func<IEnumerable<AccuracyCheck>> measure)
    {
        _cases.Clear();
        var checks = measure().ToList();
        var checksum = SumCases();

        return Use($"python/{name}.txt", lines =>
        {
            var blocks = ReadBlocks(lines);
            if (blocks[0]["checksum"][0] != checksum)
                throw new FormatException("It was made for other cases than those that Covary gets. Make it again");

            var rows = blocks.Skip(1).ToDictionary(block => string.Join(" ", block["row"]));
            Expect(checks.Count, rows.Count, "rows");

            return checks.Select(check => AddPython(check, rows[check.What])).ToList();
        });
    }

    /// <summary>The parts of a row that are not a library.</summary>
    private static readonly string[] Facts = ["row", "highest typical", "also", "note"];

    private static AccuracyCheck AddPython(AccuracyCheck check, Dictionary<string, string[]> row) => check with
    {
        Python =
        [
            .. row.Where(part => !Facts.Contains(part.Key)).Select(part => new PythonLibrary(
                part.Key,
                ReadNumbers(part.Value[..1])[0],
                ReadNumbers(part.Value[1..2])[0],
                check.Cases[int.Parse(part.Value[2], CultureInfo.InvariantCulture) - 1].Name,
                string.Join(" ", part.Value[3..]))),
        ],
        AlsoPython = row.TryGetValue("also", out var names) ? string.Join(" ", names).Split(", ") : [],
        HighestTypical = ReadHighestTypical(check.What, row),
        PythonNote = row.TryGetValue("note", out var note) ? string.Join(" ", note) : null,
    };

    /// <summary>Null if no library answers every case, and then the row has nothing but its name.</summary>
    private static double? ReadHighestTypical(string what, Dictionary<string, string[]> row)
    {
        if (row.Count == 1) return null;

        return row.TryGetValue("highest typical", out var digits)
            ? ReadNumbers(digits)[0]
            : throw new FormatException($"It has no highest typical for {what}");
    }

    /// <summary>The SHA-256 of the cases that an area read: each file by name, without its comments.</summary>
    private string SumCases()
    {
        var text = string.Concat(_cases.Select(file => $"{file.Key}\n{string.Join("\n", file.Value)}\n"));
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    }

    /// <summary>
    /// Covary's answers to a problem. If there is none, the build stops, because the page would look better without it.
    /// </summary>
    /// <exception cref="AccuracyException">Covary throws, or gives something that is not a number.</exception>
    public static double[] Ask(string problem, Func<double[]> covary)
    {
        double[] answers;
        try
        {
            answers = covary();
        }
        catch (Exception exception)
        {
            throw new AccuracyException(
                $"The accuracy page has no result for {problem}. Covary threw: {exception.Message}", exception);
        }

        return answers.All(double.IsFinite)
            ? answers
            : throw new AccuracyException(
                $"The accuracy page has no result for {problem}. Covary gave {string.Join(", ", answers)}");
    }

    /// <summary>
    /// A case that Covary refuses on purpose. The check names it and says why, so the build stops at any other refusal,
    /// and also once Covary answers this one.
    /// </summary>
    /// <param name="why">Goes after "because", such as "rounding could change every digit".</param>
    /// <exception cref="AccuracyException">Covary answers, or throws anything but a CalculationException.</exception>
    public static AccuracyCase ExpectRefusal(string problem, string why, Func<double[]> covary)
    {
        double[] answers;
        try
        {
            answers = covary();
        }
        catch (CalculationException)
        {
            return AccuracyCase.Refused(problem, why);
        }
        catch (Exception exception)
        {
            throw new AccuracyException(
                $"The accuracy page has no result for {problem}. Covary threw: {exception.Message}", exception);
        }

        throw new AccuracyException(
            $"The accuracy page says that Covary refuses {problem}, and it gave {string.Join(", ", answers)}. " +
            "Count its digits instead");
    }

    // ----- sources -----

    /// <summary>Goes through the sets of single values that NIST has certified.</summary>
    /// <param name="check">Takes the name, what the values are, the values, and the parts of the file.</param>
    private List<T> ReadSamples<T>(Func<string, string, double[], Dictionary<string, string[]>, T> check)
    {
        (string Name, int Count)[] sets =
        [
            ("PiDigits", 5000), ("Lottery", 218), ("Lew", 200), ("Mavro", 50), ("Michelso", 100),
            ("NumAcc1", 3), ("NumAcc2", 1001), ("NumAcc3", 1001), ("NumAcc4", 1001),
        ];

        return sets.Select(set => Use($"nist/{set.Name}.txt", lines =>
        {
            var file = ReadBlocks(lines).Single();
            var values = ReadNumbers(file["data"]);
            Expect(set.Count, values.Length, "values");

            return check(set.Name, string.Join(" ", file["about"]), values, file);
        })).ToList();
    }

    private static AccuracyCheck CompareWithArb(
        string area, string what, string note, IReadOnlyList<AccuracyCase> cases) =>
        new(area, what, ManyDigits, "Arb, in FLINT 3.6.0", "https://flintlib.org", cases) { Note = note };

    /// <summary>Each line of the file has the numbers that go in, and then the answer.</summary>
    /// <param name="code">
    /// The compiler gives the text of <paramref name="covary"/>, such as a => ErrorFunction.Erf(a[0]). With the numbers
    /// in it, it names the case.
    /// </param>
    private IReadOnlyList<AccuracyCase> Check(
        string file,
        Func<double[], double> covary,
        int cases = 1000,
        [CallerArgumentExpression(nameof(covary))] string code = "") => Use($"arb/{file}.txt", lines =>
    {
        Expect(cases, lines.Length, "cases");

        code = code["a => ".Length..].Replace("(int)", "");
        return lines.Select(line =>
        {
            var numbers = line.Split(' ');
            var name = Regex.Replace(code, @"a\[(\d)\]", place => numbers[place.Groups[1].Value[0] - '0']);
            var ours = Ask(name, () => [covary(ReadNumbers(numbers[..^1]))]);
            var answer = double.Parse(numbers[^1], CultureInfo.InvariantCulture);

            return new AccuracyCase(
                name,
                CountLowest(ours, ExpectWhole(numbers[^1..])),
                answer.ToString("g4", CultureInfo.InvariantCulture));
        }).ToList();
    });

    // ----- digits -----

    /// <summary>The digits of the worst answer. There is one reference for each, or one for all of them.</summary>
    private static double CountLowest(double[] ours, string[] references)
    {
        if (references.Length != 1) Expect(ours.Length, references.Length, "references");

        return ours
            .Select((answer, i) => AgreeingDigits.Count(answer, references[references.Length == 1 ? 0 : i]))
            .Min();
    }

    /// <summary>The digits of a stored answer that is not Covary's.</summary>
    private static double CountBetween(string[] theirs, string[] references) =>
        CountLowest(ReadNumbers(theirs), references);

    // ----- files -----

    /// <summary>Reads the lines of a file without its comments, and names the file if it is of no use.</summary>
    /// <exception cref="AccuracyException">The file is missing or damaged, or Covary has no answer.</exception>
    private T Use<T>(string file, Func<string[], T> measure)
    {
        try
        {
            string[] lines = [.. File.ReadLines(Path.Combine(folder, file)).Where(line => !line.StartsWith('#'))];
            _cases[file] = lines;

            return measure(lines);
        }
        catch (Exception exception) when (exception is not AccuracyException)
        {
            throw new AccuracyException(
                $"The accuracy page cannot use the file accuracy/{file}. {exception.Message}", exception);
        }
    }

    /// <summary>A file that lost a part would leave out cases, and the page could look better for it.</summary>
    private static void Expect(int expected, int found, string what)
    {
        if (found != expected) throw new FormatException($"It has {found:N0} {what}, and should have {expected:N0}");
    }

    /// <summary>
    /// Arb and mpmath wrote 20 digits for every answer, zeros at the end included, so one with fewer was cut short.
    /// </summary>
    private static string[] ExpectWhole(string[] answers)
    {
        foreach (var answer in answers)
        {
            var digits = answer.Split('e')[0].TrimStart('-', '0', '.').Count(char.IsDigit);
            if (digits != 20) throw new FormatException($"The answer {answer} should have 20 digits, and has {digits}");
        }

        return answers;
    }

    private static double[] ReadNumbers(string[] words) =>
        [.. words.Select(word => double.Parse(word, CultureInfo.InvariantCulture))];

    /// <summary>
    /// The blocks of a file, which have an empty line between them. A part of a block is a name, a colon and words, and
    /// a line that starts with spaces goes on with the part above it. 500 x (1.1 1.3) is that pair 500 times.
    /// </summary>
    private static List<Dictionary<string, string[]>> ReadBlocks(string[] lines)
    {
        var text = string.Join('\n', lines).Replace("\n  ", " ");
        text = Regex.Replace(text, @"(\d+) x \((.*?)\)", pair =>
            string.Join(' ', Enumerable.Repeat(pair.Groups[2].Value, int.Parse(pair.Groups[1].Value))));

        return
        [
            .. text.Split("\n\n", StringSplitOptions.RemoveEmptyEntries).Select(block => block
                .Split('\n', StringSplitOptions.RemoveEmptyEntries)
                .Select(line => line.Split(": ", 2))
                .ToDictionary(part => part[0], part => part[1].Split(' '))),
        ];
    }
}
