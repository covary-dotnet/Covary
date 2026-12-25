using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Adds up how far random draws are from what is known, over all problems of a run. A small bias is hidden by chance in
/// one problem, and shows in the sum of thousands.
/// </summary>
/// <remarks>
/// Of n independent draws, a share of p should lie up to a certain value. The count is off by root(n * p * (1 - p)) on
/// average, its standard error. That is 16 for 1,000 draws and p = 1/2, and only 16 * root(10,000) for 10,000 such
/// problems, while a bias grows 10,000 times.
/// <para>
/// Up to 7 standard errors count as chance. More has a probability of about 3e-12, so a night with a million of these
/// checks gives a false alarm once in 1,000 years. In one problem allow 17 draws besides, as few draws are not normal:
/// Bernstein's inequality then gives at most 2 * e^(-7^2 / 2) = 5e-11 for any n and p.
/// </para>
/// </remarks>
internal sealed class Bias
{
    private const double StandardErrors = 7;

    private static readonly double[] Probabilities = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99];

    /// <summary>
    /// A new seed for each problem. Generate.Between gives the ends of its range one time in 16, and with the same seed
    /// again and again, one error would count many times. All three parts at an end are rare.
    /// </summary>
    public static Generator<long> Seed { get; } = Generate.Between(0L, 999_999).Array(3, 3)
        .Select(parts => (parts[0] * 1_000_000 + parts[1]) * 1_000_000 + parts[2]);

    private readonly SortedDictionary<string, (double Error, double Variance, int Count)> _parts = [];

    /// <summary>Compares independent draws with their distribution, here and in the sum for this part.</summary>
    public void Add(
        string part, double[] draws, Func<double, double> quantile, Func<double, double> cumulativeProbability)
    {
        foreach (var probability in Probabilities)
        {
            // whole numbers jump past the probability, so ask for the one that belongs to x
            var x = quantile(probability);
            var expected = cumulativeProbability(x);
            var count = draws.Count(draw => draw <= x);

            var (error, variance) = (count - draws.Length * expected, draws.Length * expected * (1 - expected));
            Assert.True(
                Math.Abs(error) <= StandardErrors * Math.Sqrt(variance) + 17,
                $"{count} of {draws.Length} draws are at most {x}, which has a probability of {expected}");
            Add($"{part}, up to its quantile {probability}", error, variance);
        }
    }

    /// <summary>
    /// Adds an average over draws that depend on each other, less its expected value. Nobody knows its variance, but
    /// each problem has a seed of its own, so error^2 is an estimate that is right on average.
    /// </summary>
    public void Add(string part, double error) => Add(part, error, error * error);

    /// <summary>To call once, after the last problem.</summary>
    /// <param name="mostLeft">
    /// How far each error of a part may be off on average, for draws that are only nearly right. Without it, 0.
    /// </param>
    public void AssertNone(Func<string, double>? mostLeft = null) => Assert.All(_parts, part =>
    {
        var (error, variance, count) = part.Value;
        var standardError = Math.Sqrt(variance);
        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{part.Key}: {error / standardError:F1} standard errors, {error / count:G2} on average");

        var left = mostLeft?.Invoke(part.Key) ?? 0;
        Assert.False(
            Math.Abs(error) > StandardErrors * standardError + left * count,
            $"{part.Key}: over all problems together, the draws are {error / standardError:F1} standard errors off");
    });

    /// <summary>Adds what came out less its expected value, and the variance of that.</summary>
    public void Add(string part, double error, double variance)
    {
        var (errors, variances, count) = _parts.GetValueOrDefault(part);
        _parts[part] = (errors + error, variances + variance, count + 1);
    }
}
