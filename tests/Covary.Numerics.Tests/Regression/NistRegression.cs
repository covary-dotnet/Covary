using System.Globalization;
using System.Text.RegularExpressions;
using Covary.Numerics.Regression;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// One of the 38 regressions that NIST, the US standards institute, certifies for testing software. The folder Nist has
/// its files as they were published, and each gives its source, the model, the certified answer and the points:
/// https://www.itl.nist.gov/div898/strd/, NIST Standard Reference Database 140, https://doi.org/10.18434/T43G6C.
/// </summary>
/// <param name="Name">The name of its file, such as Longley.</param>
/// <param name="Y">The values to fit.</param>
/// <param name="X">The inputs, with one array for each.</param>
/// <param name="Starts">The two starts of a nonlinear fit, the first one further away. None for a linear one.</param>
/// <param name="Coefficients">Certified. In a linear one with an intercept, that comes first.</param>
/// <param name="StandardErrors">Certified. NIST calls them the standard deviations of the estimates.</param>
/// <param name="ResidualStandardDeviation">Certified.</param>
/// <param name="RSquared">Certified for the linear ones, and NaN for the others.</param>
/// <param name="F">Certified for the linear ones: the F statistic for all slopes at once. NaN for the others.</param>
internal sealed record NistRegression(
    string Name,
    double[] Y,
    double[][] X,
    double[][] Starts,
    double[] Coefficients,
    double[] StandardErrors,
    double ResidualStandardDeviation,
    double RSquared,
    double F)
{
    /// <summary>Reads the file with this name, such as Longley.</summary>
    public static NistRegression Read(string name)
    {
        using var file = typeof(NistRegression).Assembly.GetManifestResourceStream($"Nist.{name}.dat")
            ?? throw new ArgumentException($"There is no file Nist/{name}.dat", nameof(name));
        using var reader = new StreamReader(file);
        var lines = reader.ReadToEnd().Split('\n', StringSplitOptions.TrimEntries);

        // in every file the points start on line 61, with y first, and the answer is above them
        var points = lines[60..].Where(line => line != "").Select(Numbers).ToArray();
        var answer = string.Join('\n', lines[..60]);

        // a linear file has rows such as "B1  2.07438016528926  0.165289256198347E-01", with the value and its standard
        // error. A nonlinear one has the two starts before them: "b1 =  500  250  2.3894212918E+02  2.7070075241E+00"
        var rows = Regex.Matches(answer, @"^[Bb]\d+[ =]+(.+)$", RegexOptions.Multiline)
            .Select(row => Numbers(row.Groups[1].Value))
            .ToArray();
        double[][] starts = [.. Enumerable.Range(0, rows[0].Length - 2).Select(j => Column(rows, j))];

        // a test that fits from each start would pass if there were none
        if (starts.Length != (answer.Contains("Nonlinear Least Squares") ? 2 : 0))
            throw new InvalidDataException($"{name} has {starts.Length} starts. A curve needs 2, and a line none");

        return new NistRegression(
            name,
            Column(points, 0),
            [.. Enumerable.Range(1, points[0].Length - 1).Select(j => Column(points, j))],
            starts,
            Column(rows, rows[0].Length - 2),
            Column(rows, rows[0].Length - 1),
            Find(@"Standard Deviation:? +(\d\S*)$"),
            Find(@"^R-Squared +(\S+)$"),
            Find(@"^Regression +\d.* (\S+)$")); // the last number of the first row of the analysis of variance

        double Find(string pattern)
        {
            var match = Regex.Match(answer, pattern, RegexOptions.Multiline);

            return match.Success ? Numbers(match.Groups[1].Value)[0] : double.NaN;
        }
    }

    /// <summary>Checks that a value agrees with a certified one in so many digits.</summary>
    public static void AssertDigits(string what, double certified, double actual, int digits)
    {
        var error = Math.Abs(actual / certified - 1);

        Assert.True(
            error <= Math.Pow(10, -digits),
            $"{what}: NIST has {certified}, but it was {actual}, which differs by {error:G2} of it");
    }

    /// <summary>Checks every certified value of a fit without an intercept, to so many digits.</summary>
    public void AssertCertified(NonlinearRegression fit, int digits, int digitsOfErrors, int digitsOfResiduals)
    {
        for (var j = 0; j < Coefficients.Length; j++)
        {
            AssertDigits($"{Name}, parameter {j}", Coefficients[j], fit.Parameters[j], digits);
            AssertDigits(
                $"{Name}, error of parameter {j}", StandardErrors[j], fit.StandardErrorOfParameter(j), digitsOfErrors);
        }

        AssertDigits(
            $"{Name}, residuals", ResidualStandardDeviation, fit.ResidualStandardDeviation, digitsOfResiduals);
    }

    private static double[] Column(double[][] rows, int j) => [.. rows.Select(row => row[j])];

    private static double[] Numbers(string line) =>
    [
        .. line.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(number => double.Parse(number, CultureInfo.InvariantCulture))
    ];
}
