using System.Globalization;
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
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
}
