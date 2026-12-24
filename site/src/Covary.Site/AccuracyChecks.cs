using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;

namespace Covary.Site;

/// <summary>
/// Asks Covary every problem in the accuracy folder, and counts the digits that agree with the answers there. Each file
/// says where its answers come from.
/// </summary>
/// <param name="folder">Where the files are.</param>
public sealed class AccuracyChecks(string folder)
{
    /// <summary>Which numbers on the page the build does not work out.</summary>
    public const string Stored =
        "Only Covary's answers are new each time that this page is made. NIST publishes its values. The rest is " +
        "stored: Arb (FLINT 3.6.0), mpmath 1.3.0 and the Python libraries ran in December 2026, on a Mac with Apple " +
        "silicon. The libraries used double precision, and GPyTorch none of its fast approximations.";

    /// <summary>How the Python libraries of a row are chosen.</summary>
    public const string PythonRule =
        "Beside each row are the Python libraries that do best on the same cases, up to three. The best has the most " +
        "digits in its worst case, and then in a typical case. Each of them answers every case of the row.";

    /// <summary>Why the page has other numbers when another computer makes it.</summary>
    public const string Rounding =
        "Processors and systems round some steps differently, so another computer can give other numbers. The worst " +
        "for a Gaussian process can change by a digit or more.";

    private const string GPyTorch = "GPyTorch 1.15.2";
    private const string Samples = "https://www.itl.nist.gov/div898/strd/univ/homepage.html";
    private const string Tables = "https://www.itl.nist.gov/div898/strd/anova/anova.html";

    private static readonly AccuracySource Certified = new(
        "Certified values",
        "NIST, the standards institute of the United States, publishes data together with the right answers, so that " +
        "people can test their software. The sets here are from its Standard Reference Database 140. This is the " +
        "strongest evidence on this page.");

    private static readonly AccuracySource ManyDigits = new(
        "Many digits",
        "The same calculation with 40 digits or more, in mpmath or Arb. Their rounding is far too small to matter " +
        "here. For distributions and Gaussian processes we wrote that calculation ourselves, so it shows that we " +
        "round well, and less about whether the formula is right.");

    private static readonly AccuracySource OtherLibrary = new(
        "Another library",
        "Such as GPyTorch. It has rounding errors too. If few digits agree, one of the two is less accurate, and the " +
        "number does not say which.");

    /// <summary>From the one that proves most to the one that proves least.</summary>
    public static readonly IReadOnlyList<AccuracySource> Kinds = [Certified, ManyDigits, OtherLibrary];

    /// <exception cref="AccuracyException">Covary has no answer, or a file is missing or damaged.</exception>
    public IReadOnlyList<AccuracyCheck> Measure() =>
        AddPython([.. CheckSamples(), .. CheckTables(), .. CheckFunctions(), .. CheckGaussianProcesses()]);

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

    // ----- NIST -----

    // another collection of NIST, such as its regressions, is one more method like these two, with its files in nist

    private IEnumerable<AccuracyCheck> CheckSamples()
    {
        (string Name, int Count)[] sets =
        [
            ("PiDigits", 5000), ("Lottery", 218), ("Lew", 200), ("Mavro", 50), ("Michelso", 100),
            ("NumAcc1", 3), ("NumAcc2", 1001), ("NumAcc3", 1001), ("NumAcc4", 1001),
        ];
        var cases = sets.Select(set => Use($"nist/{set.Name}.txt", lines =>
        {
            var file = ReadBlocks(lines).Single();
            var values = ReadNumbers(file["data"]);
            Expect(set.Count, values.Length, "values");
            var about = string.Join(" ", file["about"]);

            // all at once, and one value after the other
            var answers = Ask($"the statistics of {set.Name}", () =>
            {
                var running = new RunningStatistics();
                foreach (var value in values)
                {
                    running.Add(value);
                }

                return [values.Mean(), running.Mean, values.SampleStandardDeviation(), running.SampleStandardDeviation];
            });

            // the values start at lag -(n - 1), so lag 1 is entry n
            var correlation = Ask(
                $"the autocorrelation of {set.Name}",
                () => [CrossCorrelation.Between(values, values).Values[values.Length]]);

            var certified = file["standard deviation"];
            return (
                Mean: new AccuracyCase(about, CountLowest(answers[..2], file["mean"])),
                Deviation: new AccuracyCase(
                    about,
                    CountLowest(answers[2..], certified),
                    Limit: CountBetween(ExpectWhole(file["standard deviation of the doubles"]), certified)),
                Correlation: new AccuracyCase(about, CountLowest(correlation, file["autocorrelation"])));
        })).ToList();

        yield return new("Statistics", "Mean", Certified, "NIST", Samples, [.. cases.Select(one => one.Mean)]);
        yield return new(
            "Statistics", "Standard deviation", Certified, "NIST", Samples, [.. cases.Select(one => one.Deviation)])
        {
            Note = "In some of the sets, values such as 10000000.2 differ only in the last digit. Rounding them to " +
                   "doubles already changes the standard deviation.",
        };
        yield return new(
            "Signals", "Autocorrelation, of each value with the next", Certified, "NIST", Samples,
            [.. cases.Select(one => one.Correlation)]);
    }

    private IEnumerable<AccuracyCheck> CheckTables()
    {
        (string Name, int Groups, int Count)[] sets =
        [
            ("SiRstv", 5, 25), ("AtmWtAg", 2, 48),
            ("SmLs01", 9, 189), ("SmLs02", 9, 1809), ("SmLs03", 9, 18009),
            ("SmLs04", 9, 189), ("SmLs05", 9, 1809), ("SmLs06", 9, 18009),
            ("SmLs07", 9, 189), ("SmLs08", 9, 1809), ("SmLs09", 9, 18009),
        ];
        var cases = sets.Select(set => Use($"nist/{set.Name}.txt", lines =>
        {
            var file = ReadBlocks(lines).Single();
            double[][] groups =
                [.. file.Where(part => part.Key.StartsWith("group")).Select(part => ReadNumbers(part.Value))];
            Expect(set.Groups, groups.Length, "groups");
            Expect(set.Count, groups.Sum(group => group.Length), "values");

            return new AccuracyCase(
                string.Join(" ", file["about"]),
                CountLowest(Ask($"F of {set.Name}", () => [HypothesisTest.OneWayAnova(groups).Statistic]), file["F"]),
                Limit: CountBetween(ExpectWhole(file["F of the doubles"]), file["F"]));
        }));

        yield return new("Statistics", "One-way analysis of variance, F", Certified, "NIST", Tables, [.. cases])
        {
            Note = "In some of the sets, values such as 1000000000000.4 differ only after the decimal point. " +
                   "Rounding them to doubles already changes F.",
        };
    }

    // ----- Arb -----

    private IEnumerable<AccuracyCheck> CheckFunctions()
    {
        const string Special = "Special functions";
        const string Distributions = "Distributions";

        yield return CompareWithArb(
            Special,
            "Log of the gamma function, and its first two derivatives",
            "x up to 1,000,000, from 0.001 for the log and from 0.01 for the others. A quarter of the cases are the " +
            "log close to 1 or 2, where it is close to 0.",
            [
                .. Check("GammaFunction.Log", a => GammaFunction.Log(a[0])),
                .. Check("GammaFunction.Log-near-1-and-2", a => GammaFunction.Log(a[0])),
                .. Check("GammaFunction.Digamma", a => GammaFunction.Digamma(a[0])),
                .. Check("GammaFunction.Trigamma", a => GammaFunction.Trigamma(a[0])),
            ]);
        yield return CompareWithArb(
            Special,
            "Incomplete gamma and beta functions",
            "For gamma, shapes a from 0.1 to 100,000, and x from a / 2 to 2a. For beta, shapes from 0.1 to 10,000, " +
            "and x within 3 standard deviations of the mean. 141 cases with an answer below 1e-300 are left out.",
            [
                .. Check("GammaFunction.RegularizedLower", a => GammaFunction.RegularizedLower(a[0], a[1]), cases: 958),
                .. Check("GammaFunction.RegularizedUpper", a => GammaFunction.RegularizedUpper(a[0], a[1]), cases: 901),
                .. Check("BetaFunction.Regularized", a => BetaFunction.Regularized(a[0], a[1], a[2])),
            ]);
        yield return CompareWithArb(
            Special,
            "Error functions, erf and erfc",
            "x up to 5 for erf, and from -3 to 26 for erfc.",
            [
                .. Check("ErrorFunction.Erf", a => ErrorFunction.Erf(a[0])),
                .. Check("ErrorFunction.Erfc", a => ErrorFunction.Erfc(a[0])),
            ]);
        yield return CompareWithArb(
            Special,
            "Bessel functions J, Y, I and K, and the logs of I and K",
            "Orders 0, 1, 2.5, 7 and 20, and x up to 1,000 for J and Y, 500 for I and K, and 10,000 for the logs.",
            [
                .. Check("BesselFunction.J", a => BesselFunction.J(a[0], a[1])),
                .. Check("BesselFunction.Y", a => BesselFunction.Y(a[0], a[1])),
                .. Check("BesselFunction.I", a => BesselFunction.I(a[0], a[1])),
                .. Check("BesselFunction.K", a => BesselFunction.K(a[0], a[1])),
                .. Check("BesselFunction.LogI", a => BesselFunction.LogI(a[0], a[1])),
                .. Check("BesselFunction.LogK", a => BesselFunction.LogK(a[0], a[1])),
            ]);
        yield return CompareWithArb(
            Special,
            "Elliptic integrals, complete and up to an angle",
            "m from 0 to 1 for the complete ones. Up to an angle, m from 0 to 0.999, and angles from 0.01 to 1.57, " +
            "just below pi / 2. Larger angles are not measured.",
            [
                .. Check("EllipticIntegral.K", a => EllipticIntegral.K(a[0])),
                .. Check("EllipticIntegral.E", a => EllipticIntegral.E(a[0])),
                .. Check("EllipticIntegral.F", a => EllipticIntegral.F(a[0], a[1])),
                .. Check("EllipticIntegral.E-up-to-an-angle", a => EllipticIntegral.E(a[0], a[1])),
            ]);
        yield return CompareWithArb(
            Special,
            "Exponential, logarithmic, sine and cosine integrals",
            "x up to 500 for E1 and Ei, 1,000 for sine and cosine, and 1,000,000,000 for the logarithmic one.",
            [
                .. Check("ExponentialIntegral.E1", a => ExponentialIntegral.E1(a[0])),
                .. Check("ExponentialIntegral.Ei", a => ExponentialIntegral.Ei(a[0])),
                .. Check("ExponentialIntegral.LogarithmicIntegral", a => ExponentialIntegral.LogarithmicIntegral(a[0])),
                .. Check("TrigonometricIntegral.Si", a => TrigonometricIntegral.Si(a[0])),
                .. Check("TrigonometricIntegral.Ci", a => TrigonometricIntegral.Ci(a[0])),
            ]);
        yield return CompareWithArb(
            Special,
            "Legendre, Chebyshev, Hermite and Laguerre polynomials",
            "Degrees up to 100 for Legendre and Chebyshev, and to 60 for the others.",
            [
                .. Check("OrthogonalPolynomial.Legendre", a => OrthogonalPolynomial.Legendre((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Chebyshev", a => OrthogonalPolynomial.Chebyshev((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Hermite", a => OrthogonalPolynomial.Hermite((int)a[0], a[1])),
                .. Check("OrthogonalPolynomial.Laguerre", a => OrthogonalPolynomial.Laguerre((int)a[0], a[1])),
            ]);
        yield return CompareWithArb(
            Distributions,
            "Normal: probabilities and quantiles",
            "From 37 standard deviations below the mean to 8 above it.",
            [
                .. Check(
                    "Normal.CumulativeProbability",
                    a => Normal.FromStandardDeviation(0, 1).CumulativeProbability(a[0])),
                .. Check("Normal.Quantile", a => Normal.FromStandardDeviation(0, 1).Quantile(a[0])),
            ]);
        yield return CompareWithArb(
            Distributions,
            "Student t, chi-squared, F, gamma and beta: probabilities or quantiles",
            "Up to 1,000 degrees of freedom for t and chi-squared, 50 and 2,000 for F, and shapes up to 10,000 for " +
            "gamma and 1,000 for beta.",
            [
                .. Check("StudentT.CumulativeProbability", a => new StudentT(a[0]).CumulativeProbability(a[1])),
                .. Check("StudentT.Quantile", a => new StudentT(a[0]).Quantile(a[1])),
                .. Check("ChiSquared.ProbabilityAbove", a => new ChiSquared(a[0]).ProbabilityAbove(a[1])),
                .. Check("FisherF.ProbabilityAbove", a => new FisherF(a[0], a[1]).ProbabilityAbove(a[2])),
                .. Check("Gamma.Quantile", a => new Gamma(a[0], 1).Quantile(a[1])),
                .. Check("Beta.Quantile", a => new Beta(a[0], a[1]).Quantile(a[2])),
            ]);
        yield return CompareWithArb(
            Distributions,
            "Counts: binomial, Poisson and hypergeometric",
            "Up to 100,000 flips, a Poisson mean of 10,000, and a population of 1,000,000. Each count is within " +
            "about 6 standard deviations of the mean.",
            [
                .. Check("Binomial.Probability", a => new Binomial((int)a[0], a[1]).Probability((int)a[2])),
                .. Check(
                    "Binomial.CumulativeProbability",
                    a => new Binomial((int)a[0], a[1]).CumulativeProbability((int)a[2])),
                .. Check("Poisson.Probability", a => new Poisson(a[0]).Probability((int)a[1])),
                .. Check("Poisson.CumulativeProbability", a => new Poisson(a[0]).CumulativeProbability((int)a[1])),
                .. Check(
                    "Hypergeometric.Probability",
                    a => new Hypergeometric((int)a[0], (int)a[1], (int)a[2]).Probability((int)a[3])),
            ]);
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

    // ----- mpmath and GPyTorch -----

    private static readonly Dictionary<string, Kernel> OneInput = new()
    {
        ["Rbf"] = new Rbf(1.3, 2),
        ["Matern12"] = new Matern12(1.3, 2),
        ["Matern32"] = new Matern32(1.3, 2),
        ["Matern52"] = new Matern52(1.3, 2),
        ["RationalQuadratic"] = new RationalQuadratic(1.3, alpha: 0.7, variance: 2),
        ["Periodic"] = new Periodic(0.8, period: 2.7, variance: 2),
        ["Linear"] = new Linear(slopeVariance: 0.7, interceptVariance: 2, center: 0),
        ["Rbf * Periodic + Matern32"] = new Rbf(4, 1.5) * new Periodic(1.1, 2.7, 1.2) + new Matern32(0.6, 0.5),
        ["Linear + Rbf"] = new Linear(0.7, 2, 0) + new Rbf(1.5, 2),
    };

    private static readonly Dictionary<string, Kernel> TwoInputs = new()
    {
        ["Rbf"] = new Rbf([1.5, 4], 2),
        ["Matern12"] = new Matern12([1.5, 4], 2),
        ["Matern32"] = new Matern32([1.5, 4], 2),
        ["Matern52"] = new Matern52([1.5, 4], 2),
        ["RationalQuadratic"] = new RationalQuadratic([1.5, 4], alpha: 0.7, variance: 2),
    };

    private IEnumerable<AccuracyCheck> CheckGaussianProcesses()
    {
        const string Note =
            "Seven kernels and two combinations of them, with 6 and with 60 readings, and with more and less noise.";
        (string Quantity, string What)[] rows =
        [
            ("mean", "Predicted mean"),
            ("variance", "Predicted variance"),
            ("log marginal likelihood", "Log marginal likelihood"),
        ];
        var problems = FitAll(1, 6).Concat(FitAll(1, 60)).Concat(FitAll(2, 6)).Concat(FitAll(2, 60)).ToList();

        foreach (var (quantity, what) in rows)
        {
            yield return new("Gaussian processes", what, ManyDigits, "mpmath, 50 digits", "https://mpmath.org",
            [
                .. problems.Select(problem => new AccuracyCase(
                    problem.Name,
                    CountLowest(problem.Ours[quantity], ExpectWhole(problem.File[$"{quantity}, mpmath"])))),
            ])
            {
                Note = Note,
            };
        }

        foreach (var (quantity, what) in rows)
        {
            yield return new("Gaussian processes", what, OtherLibrary, GPyTorch, "https://gpytorch.ai",
            [
                .. problems.Select(problem => new AccuracyCase(
                    problem.Name,
                    CountLowest(problem.Ours[quantity], problem.File[$"{quantity}, GPyTorch"]),
                    Other: CountBetween(problem.File[$"{quantity}, GPyTorch"], problem.File[$"{quantity}, mpmath"]))),
            ])
            {
                Note = Note,
                Other = "mpmath",
            };
        }
    }

    /// <summary>Every kernel, with much noise and with little, on the same places.</summary>
    private List<GaussianProcessProblem> FitAll(int inputs, int readings)
    {
        var plural = inputs == 1 ? "" : "s";
        var kernels = inputs == 1 ? OneInput : TwoInputs;

        return Use($"gaussian-processes/{inputs}-input{plural}-{readings}-readings.txt", lines =>
        {
            var blocks = ReadBlocks(lines);
            var x = ReadNumbers(blocks[0]["observed at"]).Chunk(inputs).ToArray();
            var places = ReadNumbers(blocks[0]["predicted at"]).Chunk(inputs).ToArray();
            Expect(readings, x.Length, "readings");
            Expect(8, places.Length, "places to predict at");
            Expect(2 * kernels.Count, blocks.Count - 1, "problems");

            return blocks.Skip(1).Select(file =>
            {
                var kernel = string.Join(" ", file["kernel"]);
                var noise = ReadNumbers(file["noise"])[0];
                var name = $"the kernel {kernel}, with {readings} readings of {inputs} input{plural} and a noise " +
                           $"variance of {noise}";
                var y = ReadNumbers(file["y"]);
                Expect(readings, y.Length, "values of y");

                var ours = Ask(name, () =>
                {
                    var posterior = new GaussianProcess(kernels[kernel], noise).Fit(Matrix<double>.From(x), y);
                    var predictions = places.Select(place => posterior.Predict(place)).ToList();

                    return
                    [
                        .. predictions.Select(prediction => prediction.Mean),
                        .. predictions.Select(prediction => prediction.Variance),
                        posterior.LogMarginalLikelihood,
                    ];
                });

                return new GaussianProcessProblem(name, file, new Dictionary<string, double[]>
                {
                    ["mean"] = ours[..places.Length],
                    ["variance"] = ours[places.Length..^1],
                    ["log marginal likelihood"] = ours[^1..],
                });
            }).ToList();
        });
    }

    private sealed record GaussianProcessProblem(
        string Name, Dictionary<string, string[]> File, Dictionary<string, double[]> Ours);

    // ----- Python libraries -----

    /// <summary>
    /// Puts the libraries of python.txt beside each check. A check against another library has none, because those are
    /// the same cases as against mpmath.
    /// </summary>
    private IReadOnlyList<AccuracyCheck> AddPython(IReadOnlyList<AccuracyCheck> checks) => Use("python.txt", lines =>
    {
        var blocks = ReadBlocks(lines);
        if (blocks[0]["checksum"][0] != SumCases())
            throw new FormatException("It was made for other cases than those in the files beside it. Make it again");

        var rows = blocks.Skip(1).ToDictionary(block => string.Join(" ", block["row"]));
        Expect(checks.Count(check => check.Kind != OtherLibrary), rows.Count, "rows");

        return checks.Select(check => check.Kind == OtherLibrary ? check : check with
        {
            Python =
            [
                .. rows[check.What].Where(part => part.Key is not ("row" or "also")).Select(part => new PythonLibrary(
                    part.Key,
                    ReadNumbers(part.Value[..1])[0],
                    ReadNumbers(part.Value[1..2])[0],
                    check.Cases[int.Parse(part.Value[2], CultureInfo.InvariantCulture) - 1].Name,
                    string.Join(" ", part.Value[3..]))),
            ],
            AlsoPython = rows[check.What].TryGetValue("also", out var names) ? string.Join(" ", names).Split(", ") : [],
        }).ToList();
    });

    /// <summary>The SHA-256 of the numbers in all the files of cases, without their comments.</summary>
    private string SumCases()
    {
        var files = Directory.GetDirectories(folder)
            .SelectMany(Directory.GetFiles)
            .Select(file => Path.GetRelativePath(folder, file).Replace('\\', '/'))
            .Order(StringComparer.Ordinal);
        var text = string.Concat(files.Select(file => Use(file, lines =>
            $"{file}\n{string.Concat(lines.Select(line => $"{line}\n"))}")));

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    }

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
            return measure([.. File.ReadLines(Path.Combine(folder, file)).Where(line => !line.StartsWith('#'))]);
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
