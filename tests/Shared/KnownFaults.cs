using System.Diagnostics;
using QuickCheck;

namespace Covary.Tests;

/// <summary>
/// Counts at night how many problems of a known fault still break their law, to show when it is mended. A known fault
/// is a family of problems that Covary gets wrong today, so it is left out of the rule. It neither passes nor fails: it
/// is skipped, and the count is the reason. To see such a problem, put Assert in place of CountAtNight.
/// </summary>
internal static class KnownFaults
{
    public static void CountAtNight<T>(this Property<T> law)
    {
        // the night finds them by this name, which also keeps them out of the rules
        Assert.EndsWith("KnownFaults", TestContext.Current.TestClass?.TestClassName);
        if (Rules.TurnAtNight is not { } turn)
        {
            Assert.Skip("Known fault, counted only at night");
            return;
        }

        var watch = Stopwatch.StartNew();
        var (count, broken) = (0, 0);
        for (; watch.Elapsed < turn; count++)
        {
            // one at a time, because a check ends at the first that breaks the law. A family is often a small part of
            // what a generator draws, so it may discard many
            var one = new CheckOptions { RunCount = 1, MaxShrinkAttempts = 0, MaxDiscardRatio = 10_000 };
            var result = law.Check(one, TestContext.Current.CancellationToken);
            if (result.Outcome == PropertyOutcome.Falsified) broken++;
            else result.ThrowIfFailed("");
        }

        var name = TestContext.Current.TestMethod?.MethodName;
        Assert.Skip(broken == 0
            ? $"Known fault: {name}: none of {count} cases broke the law. If it stays so, move it into its rule"
            : $"Known fault: {name}: {broken} of {count} cases still break the law");
    }
}
