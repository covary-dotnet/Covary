using System.Diagnostics;
using System.Globalization;
using QuickCheck;

namespace Covary.Tests;

/// <summary>
/// Checks a rule on random problems. A pull request has the same few each time, so it cannot fail by chance. With
/// COVARY_RULE_SECONDS set, as at night, each rule gets new ones for that long.
/// </summary>
/// <remarks>
/// A rule that is slow to check, or whose faults are rare, can take several turns of that time. After a failure
/// QuickCheck looks for a smaller problem that fails too, 10,000 times at most. If one check takes long, allow fewer,
/// or the night ends before the report.
/// </remarks>
internal static class Rules
{
    /// <summary>How long a rule gets at night, or null in a pull request.</summary>
    public static TimeSpan? TurnAtNight { get; } =
        Environment.GetEnvironmentVariable("COVARY_RULE_SECONDS") is { Length: > 0 } seconds
            ? TimeSpan.FromSeconds(double.Parse(seconds, CultureInfo.InvariantCulture))
            : null;

    public static void CheckOn<T>(this Property<T> rule, int cases, int turns = 1, int maxShrinkAttempts = 10_000)
    {
        // the night finds the rules by this name, so a rule in another class would never run there
        Assert.EndsWith("Rules", TestContext.Current.TestClass?.TestClassName);

        if (TurnAtNight is not { } turn)
        {
            // Property.Cover says how many of the problems have to be hard. These are always the same, so insist on it
            var result = Run(new CheckOptions { Seed = 1, RunCount = cases });
            Assert.True(result.Statistics.Coverage.All(share => share.IsMet), result.ToString());
            TestContext.Current.TestOutputHelper?.WriteLine(result.ToString());
            return;
        }

        var watch = Stopwatch.StartNew();
        var count = 0;
        do
        {
            Run(new CheckOptions { RunCount = cases }); // without a Seed, it is a new one each time
            count += cases;
        }
        while (watch.Elapsed < turns * turn);

        TestContext.Current.TestOutputHelper?.WriteLine($"{count} cases in {watch.Elapsed.TotalSeconds:F0} s");

        PropertyResult<T> Run(CheckOptions problems)
        {
            problems = problems with { MaxShrinkAttempts = maxShrinkAttempts };
            var result = rule.Check(problems, TestContext.Current.CancellationToken);
            var options = $"new CheckOptions {{ Replay = Replay.Parse(\"{result.Replay}\") }}";
            result.ThrowIfFailed($".Assert({options}) in place of .CheckOn");

            return result;
        }
    }

    /// <summary>
    /// The most of these cases that may go wrong, if a small share usually does. A count varies by the root of what is
    /// expected, and 5 times that is no chance.
    /// </summary>
    public static double MostOf(int cases, double usualShare) =>
        usualShare * cases + 5 * Math.Sqrt(usualShare * cases) + 1;
}
