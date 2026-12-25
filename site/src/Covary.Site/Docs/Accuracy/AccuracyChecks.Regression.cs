using System.Text.RegularExpressions;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Tests.Regression;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckRegression()
    {
        const string Area = "Regression";
        const string Lines = "https://www.itl.nist.gov/div898/strd/lls/lls.shtml";
        const string Curves = "https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml";

        var answers = Use("nist/regression/answers.txt", ReadBlocks).ToDictionary(set => set["set"][0]);
        Expect(38, answers.Count, "sets");

        yield return new(
            Area, "Linear regression: coefficients and standard errors", Certified, "NIST", Lines, CheckLines(answers))
        {
            Note = "The worst number of each set counts. In Filip, ten powers of x nearly determine each other, with " +
                   "a condition number of 2e15. In Wampler5, the noise is 200,000 times as large as the " +
                   "coefficients.",
        };

        var curves = CheckCurves(answers);
        yield return new(
            Area, "Nonlinear regression: parameters and standard errors", Certified, "NIST", Curves, curves)
        {
            Note = "27 curves, each from the two starts that NIST gives, one of them far away. The noise in Lanczos1 " +
                   "is so small that doubles keep only 3 digits of its standard errors.",
        };

        yield return new(
            Area, "Logistic and Poisson regression: coefficients and standard errors", ManyDigits, "mpmath, 80 digits",
            MpmathUrl, CheckLikelihoods())
        {
            Note = "Ten made-up sets for each, with 20 to 200 points and one to six inputs. Some are hard: years " +
                   "that are far from 0, two inputs with a correlation of 0.9999, powers of x, and a curve that is " +
                   "nearly a step.",
        };
    }

    private List<AccuracyCase> CheckLines(Dictionary<string, Dictionary<string, string[]>> answers)
    {
        // the powers of x in each, or 0 for a line through the origin
        (string Name, int Powers)[] sets =
        [
            ("Norris", 1), ("Pontius", 2), ("NoInt1", 0), ("NoInt2", 0), ("Filip", 10), ("Longley", 1),
            ("Wampler1", 5), ("Wampler2", 5), ("Wampler3", 5), ("Wampler4", 5), ("Wampler5", 5),
        ];

        return [.. sets.Select(set => Use($"nist/regression/{set.Name}.txt", lines =>
        {
            var (x, y) = ReadPoints(lines);
            var answer = answers[set.Name];
            var values = set.Powers == 0
                ? Ask(
                    $"{nameof(NonlinearRegression)}.{nameof(NonlinearRegression.Fit)} of {set.Name}",
                    () => ReadFit(NonlinearRegression.Fit(x[0], y, (x, p) => p[0] * x, [1])))
                : Ask($"{nameof(LinearRegression)}.{nameof(LinearRegression.Fit)} of {set.Name}", () =>
                {
                    var inputs = set.Powers == 1
                        ? Matrix<double>.FromColumns(x)
                        : Matrix<double>.Create(y.Length, set.Powers, (i, j) => Math.Pow(x[0][i], j + 1));
                    var fit = LinearRegression.Fit(inputs, y);

                    return
                    [
                        fit.Intercept,
                        .. fit.Slopes.ToArray(),
                        fit.StandardErrorAt(new double[inputs.Columns]), // where every input is 0: of the intercept
                        .. Enumerable.Range(0, inputs.Columns).Select(fit.StandardErrorOfSlope),
                    ];
                });

            return CompareFit(set.Name, values, answer);
        }))];
    }

    private List<AccuracyCase> CheckCurves(Dictionary<string, Dictionary<string, string[]>> answers)
    {
        string[] names = [.. NistCurves.ByName.Keys, "Nelson"];

        return [.. names.SelectMany(name => Use($"nist/regression/{name}.txt", lines =>
        {
            var (x, y) = ReadPoints(lines);

            // a row such as b1 =  500  250  2.3894212918E+02  2.7070075241E+00: two starts, the answer and its error
            var rows = lines[..60]
                .Select(line => Regex.Match(line, @"^\s*b\d+ =\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s*$"))
                .Where(row => row.Success)
                .ToList();
            Expect(answers[name]["values"].Length, rows.Count, "parameters");

            return new[] { "far", "near" }.Select((distance, i) =>
            {
                var start = ReadNumbers([.. rows.Select(row => row.Groups[i + 1].Value)]);
                var problem = $"{name} from the {distance} start";
                double[] Fit() => ReadFit(FitCurve(name, x, y, start));

                // a known weakness. If it is mended, the build stops here, and the case counts like the others
                if (problem == "MGH10 from the far start")
                    return ExpectRefusal(problem, "its search ends before it gets to the answer", Fit);

                var fit = $"{nameof(NonlinearRegression)}.{nameof(NonlinearRegression.Fit)} of {problem}";
                return CompareFit(problem, Ask(fit, Fit), answers[name]);
            }).ToList();
        }))];
    }

    private static NonlinearRegression FitCurve(string name, double[][] x, double[] y, double[] start)
    {
        if (name != "Nelson") return NonlinearRegression.Fit(x[0], y, NistCurves.ByName[name], start);

        // log(y) = p0 - p1 * x0 * exp(-p2 * x1) has two inputs, so give it the number of the point, and look them up
        double[] points = [.. Enumerable.Range(0, y.Length)];
        double[] logs = [.. y.Select(value => Math.Log(value))];

        return NonlinearRegression.Fit(
            points, logs, (i, p) => p[0] - p[1] * x[0][(int)i] * Dual.Exp(-p[2] * x[1][(int)i]), start);
    }

    private List<AccuracyCase> CheckLikelihoods() => Use("regression/logistic-and-poisson.txt", lines =>
    {
        var sets = ReadBlocks(lines);
        Expect(20, sets.Count, "sets");

        return sets.Select(set =>
        {
            var name = string.Join(" ", set["name"]);
            var x = Matrix<double>.FromColumns(
                [.. set.Where(part => part.Key.StartsWith('x')).Select(part => ReadNumbers(part.Value))]);
            int[] y = [.. set["y"].Select(int.Parse)];
            var inputs = Enumerable.Range(0, x.Columns);

            var ours = name.StartsWith("logistic")
                ? Ask($"{nameof(LogisticRegression)}.{nameof(LogisticRegression.Fit)} of {name}", () =>
                {
                    var fit = LogisticRegression.Fit(x, [.. y.Select(value => value == 1)]);
                    return [fit.Intercept, .. fit.Slopes.ToArray(), .. inputs.Select(fit.StandardErrorOfSlope)];
                })
                : Ask($"{nameof(PoissonRegression)}.{nameof(PoissonRegression.Fit)} of {name}", () =>
                {
                    var fit = PoissonRegression.Fit(x, y);
                    return [fit.Intercept, .. fit.Slopes.ToArray(), .. inputs.Select(fit.StandardErrorOfSlope)];
                });

            return new AccuracyCase(
                name, CountLowest(ours, ExpectWhole([.. set["coefficients"], .. set["standard errors"]])));
        }).ToList();
    });

    private static double[] ReadFit(NonlinearRegression fit) =>
    [
        .. fit.Parameters.ToArray(),
        .. Enumerable.Range(0, fit.Parameters.Length).Select(fit.StandardErrorOfParameter),
    ];

    /// <summary>Compares the values of a fit, and then their standard errors, with those in the answers.</summary>
    private static AccuracyCase CompareFit(string name, double[] ours, Dictionary<string, string[]> answer)
    {
        // a fit through every point has standard errors of 0, and then the file has none
        var references = ExpectWhole([.. answer["values"], .. answer.GetValueOrDefault("standard errors", [])]);

        return new AccuracyCase(
            name,
            CountLowest(ours[..references.Length], references),
            Limit: ReadNumbers(answer["digits of the doubles"])[0]);
    }

    /// <summary>In every file of NIST the points start on line 61, with y first.</summary>
    private static (double[][] X, double[] Y) ReadPoints(string[] lines)
    {
        var points = lines[60..]
            .Where(line => line.Trim() != "")
            .Select(line => ReadNumbers(line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)))
            .ToList();
        double[] Column(int j) => [.. points.Select(point => point[j])];

        return ([.. Enumerable.Range(1, points[0].Length - 1).Select(Column)], Column(0));
    }
}
