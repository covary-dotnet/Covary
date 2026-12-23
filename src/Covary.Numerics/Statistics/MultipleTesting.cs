using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// Adjusts the p-values of many tests, so that each can be compared with 0.05 as if it were the only one. Without this,
/// 20 independent tests of true null hypotheses have a chance of $1 - 0.95^{20}$, or 64%, of at least one p-value of
/// 0.05 or less.
/// </summary>
/// <remarks>
/// Pass the p-values of every test that you ran, and not only the small ones. Use <see cref="Holm"/> if one false
/// alarm would do harm, and <see cref="BenjaminiHochberg"/> to pick out candidates for a closer look.
/// </remarks>
public static class MultipleTesting
{
    /// <summary>
    /// The Holm-Bonferroni method. If you reject every null hypothesis with an adjusted p-value of 0.05 or less, the
    /// chance of even one false alarm is at most 5%. The tests may depend on each other in any way.
    /// </summary>
    /// <returns>The adjusted p-values, in the order of the originals.</returns>
    public static double[] Holm(ReadOnlySpan<double> pValues)
    {
        var (sorted, positions) = Sort(pValues);

        // the chance of a false alarm in n tests is at most the sum of theirs, so Bonferroni multiplies them all by n
        // Holm goes from the smallest up, and stops at the first that is not rejected. Once i are, only n - i are left
        // that could give the first false alarm, so multiply by that. No later one can be rejected before an earlier
        // one, so never go down: 0.01, 0.02, 0.03 become 0.03, 0.04, 0.04
        var adjusted = new double[sorted.Length];
        var largest = 0.0;
        for (var i = 0; i < sorted.Length; i++)
        {
            largest = Math.Max(largest, Math.Min(1, (sorted.Length - i) * sorted[i]));
            adjusted[positions[i]] = largest;
        }

        return adjusted;
    }

    /// <summary>
    /// The Benjamini-Hochberg method. If you reject every null hypothesis with an adjusted p-value of 0.05 or less, on
    /// average at most 5% of those are false alarms (the false discovery rate). It finds more than <see cref="Holm"/>.
    /// </summary>
    /// <returns>The adjusted p-values, in the order of the originals.</returns>
    /// <remarks>The tests must be independent, or their p-values must tend to be small together.</remarks>
    public static double[] BenjaminiHochberg(ReadOnlySpan<double> pValues)
    {
        var (sorted, positions) = Sort(pValues);

        // n true null hypotheses give about n * p p-values of p or less. If p is the ith smallest, then i are rejected,
        // and up to a share of n * p / i are false alarms. A larger p-value can have a smaller share, and rejecting it
        // rejects all below it, so go down from the largest and keep the smallest share
        // 0.01, 0.02, 0.03 become 0.03, 0.03, 0.03
        var adjusted = new double[sorted.Length];
        var smallest = 1.0;
        for (var i = sorted.Length; i >= 1; i--)
        {
            smallest = Math.Min(smallest, sorted.Length * sorted[i - 1] / i);
            adjusted[positions[i - 1]] = smallest;
        }

        return adjusted;
    }

    private static (double[] Sorted, int[] Positions) Sort(ReadOnlySpan<double> pValues)
    {
        if (pValues.IsEmpty) throw new ArgumentException("At least one p-value is required", nameof(pValues));
        for (var i = 0; i < pValues.Length; i++) CheckFromZeroToOne(pValues[i], $"pValues[{i}]");

        var sorted = pValues.ToArray();
        var positions = Enumerable.Range(0, sorted.Length).ToArray();
        Array.Sort(sorted, positions);

        return (sorted, positions);
    }
}
