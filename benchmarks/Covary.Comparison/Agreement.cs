using BenchmarkDotNet.Running;
using Covary.Comparison.Distributions;
using Covary.Comparison.Libraries;
using Covary.Numerics.Distributions;

namespace Covary.Comparison;

/// <summary>
/// Runs every benchmark and compares the answers of the libraries, so that none of them can win by being wrong.
/// </summary>
internal static class Agreement
{
    // the largest difference allowed, as a share. Rounding stays well below it, and a wrong method is far above it
    private const double Tolerance = 1e-9;

    public static void Check(IEnumerable<BenchmarkCase> benchmarks)
    {
        foreach (var row in benchmarks.GroupBy(Report.RowName))
        {
            var method = row.First().Descriptor.WorkloadMethod.Name;
            var isProbability = method == nameof(NormalComparison.Probabilities);
            var answers = row.Select(Run).ToList();
            var first = answers[0];
            foreach (var answer in answers)
            {
                if (answer.Numbers.Length != first.Numbers.Length)
                    throw new InvalidOperationException(
                        $"{row.Key}: {answer.Library} gives {answer.Numbers.Length} numbers, "
                        + $"and {first.Library} {first.Numbers.Length}");

                if (method == nameof(NormalComparison.Samples)) CheckSamples(answer);
                else CheckSame(row.Key, answer, first, isProbability);
            }

            // a filter can leave one library
            var result = answers.Count > 1 ? "The answers agree" : "Nothing to compare with";
            Console.WriteLine($"{result}: {row.Key}");
        }
    }

    private static Answer Run(BenchmarkCase benchmark)
    {
        var type = benchmark.Descriptor.Type;
        var comparison = (Comparison)Activator.CreateInstance(type)!;
        foreach (var parameter in benchmark.Parameters.Items)
        {
            type.GetProperty(parameter.Name)!.SetValue(comparison, parameter.Value);
        }

        benchmark.Descriptor.GlobalSetupMethod!.Invoke(comparison, null);

        // run it twice, because the second answer is wrong if the first run changed the input
        benchmark.Descriptor.WorkloadMethod.Invoke(comparison, null);
        var answer = benchmark.Descriptor.WorkloadMethod.Invoke(comparison, null)!;

        return new Answer(comparison.Library, answer as double[] ?? comparison.Library.Read(answer));
    }

    private static void CheckSame(string name, Answer answer, Answer first, bool isProbability)
    {
        // an entry that should be 0 holds only rounding error, so measure the difference against the largest entry
        // a probability of 1e-9 is an answer of its own
        var largest = first.Numbers.Max(Math.Abs);
        for (var i = 0; i < first.Numbers.Length; i++)
        {
            var (actual, expected) = (answer.Numbers[i], first.Numbers[i]);
            var size = isProbability ? expected : largest;

            // written so that NaN fails too
            if (!(Math.Abs(actual - expected) <= Tolerance * size))
                throw new InvalidOperationException(
                    $"{name}: number {i} is {actual} from {answer.Library}, and {expected} from {first.Library}");
        }
    }

    /// <summary>
    /// Random numbers differ each time, so this checks their mean, their variance, and how many lie below some values.
    /// </summary>
    private static void CheckSamples(Answer answer)
    {
        var (library, samples) = answer;

        // the mean of n samples has a standard deviation of 1 / root(n), and their variance one of root(2 / n)
        // six of those are passed by chance about twice in a billion runs
        var n = samples.Length;
        var mean = samples.Average();
        var variance = samples.Sum(x => (x - mean) * (x - mean)) / (n - 1);

        if (!(Math.Abs(mean) <= 6 / Math.Sqrt(n)) || !(Math.Abs(variance - 1) <= 6 * Math.Sqrt(2.0 / n)))
            throw new InvalidOperationException(
                $"The samples of {library} have a mean of {mean} and a variance of {variance}, not 0 and 1");

        // samples of only +1 and -1 have that mean and variance too
        // a share p of n samples has a standard deviation of root(p * (1 - p) / n)
        var normal = Normal.FromStandardDeviation(0, 1);
        foreach (var z in new[] { -2, -1, 0, 1, 2 })
        {
            var p = normal.CumulativeProbability(z);
            var share = samples.Count(x => x < z) / (double)n;
            if (Math.Abs(share - p) > 6 * Math.Sqrt(p * (1 - p) / n))
                throw new InvalidOperationException(
                    $"{share:P2} of the samples of {library} are below {z}, not {p:P2}");
        }
    }

    private sealed record Answer(Library Library, double[] Numbers);
}
