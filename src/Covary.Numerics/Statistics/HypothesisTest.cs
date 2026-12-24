using System.Numerics.Tensors;
using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// Tests whether values differ from what a null hypothesis expects by more than chance explains: t-tests, chi-squared
/// tests, rank tests and more. The t-test for two groups is <see cref="WelchT"/>.
/// </summary>
/// <remarks>
/// For one mean, use <see cref="OneSampleT"/>. For two groups, <see cref="WelchT"/> or <see cref="MannWhitney"/>. For
/// pairs, such as before and after for each person, <see cref="PairedT"/>, <see cref="WilcoxonSignedRank"/> or
/// <see cref="Sign"/>. For several groups, <see cref="WelchAnova"/> or <see cref="KruskalWallis"/>, and
/// <see cref="GamesHowell"/> to see which of them differ. For counts, the chi-squared tests,
/// <see cref="FisherExact"/> for a small table, and <see cref="McNemar"/> for the same people twice. For variances,
/// <see cref="Levene"/>, or <see cref="OneSampleVariance"/> for one normal population. For whole distributions, the
/// Kolmogorov-Smirnov tests, and <see cref="ShapiroWilk"/> for a normal one. For two series that rise together,
/// <see cref="Kendall"/>.
/// <para>
/// If you run many tests, adjust their p-values with <see cref="MultipleTesting"/>. The values must be independent. For
/// readings in time, or the residuals of a fit to them, <see cref="LjungBox"/> looks for autocorrelation.
/// </para>
/// </remarks>
public static partial class HypothesisTest
{
    /// <summary>How often a random draw from the null hypothesis is as extreme as what we saw.</summary>
    private static double ShareAsExtreme(int draws, Func<bool> isAsExtreme)
    {
        // under the null hypothesis, what we saw is one more draw like the others, so count it too
        // then the p-value is never 0, and is 0.05 or less in at most 5% of samples
        var asExtreme = 1;
        for (var i = 0; i < draws; i++)
        {
            if (isAsExtreme()) asExtreme++;
        }

        return asExtreme / (draws + 1.0);
    }

    /// <summary>The method asked for, or without one, exact if that is quick.</summary>
    private static PValueMethod ExactOrAsymptotic(PValueMethod? method, bool isQuick, bool canCount, string tooLarge)
    {
        if (method is not (null or PValueMethod.Exact or PValueMethod.Asymptotic))
            throw new ArgumentException($"This test has no {method} method. Use Exact or Asymptotic", nameof(method));
        if (method == PValueMethod.Exact && !canCount)
            throw new ArgumentException($"{tooLarge}. Use Asymptotic", nameof(method));

        return method ?? (isQuick ? PValueMethod.Exact : PValueMethod.Asymptotic);
    }

    internal static HypothesisTestResult<ChiSquared> AboveChiSquared(double chiSquared, int degreesOfFreedom)
    {
        // it adds up squares, so too high and too low both make it larger, and only the upper tail is extreme
        var distribution = new ChiSquared(degreesOfFreedom);

        return new(chiSquared, distribution.ProbabilityAbove(chiSquared), distribution);
    }

    private static HypothesisTestResult<Binomial> AgainstFairCoin(int heads, int flips)
    {
        // for 8 of 10, the p-value is P(8 or more) + P(2 or fewer), and those are equal
        // for 5 of 10 the two overlap, and add up to more than 1
        var distribution = new Binomial(flips, 0.5);
        var larger = Math.Max(heads, flips - heads);

        return new(heads, Math.Min(1, 2 * distribution.ProbabilityAbove(larger - 1)), distribution);
    }

    private static double LargestSize(ReadOnlySpan<double[]> groups) =>
        groups.ToArray().Max(group => Math.Abs(TensorPrimitives.MaxMagnitude<double>(group)));

    private static void CheckPairs(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        if (first.Length != second.Length)
            throw new ArgumentException(
                $"first has {first.Length} values, but second has {second.Length}", nameof(second));
        CheckValues(first, nameof(first));
        CheckValues(second, nameof(second));
    }

    private static void CheckSeveralGroups(ReadOnlySpan<double[]> groups, int fewest)
    {
        if (groups.Length < 2) throw new ArgumentException("At least two groups are required", nameof(groups));
        for (var i = 0; i < groups.Length; i++)
        {
            CheckFinite<double>(groups[i], $"groups[{i}]");
            if (groups[i].Length < fewest)
                throw new ArgumentException(
                    $"groups[{i}] has {groups[i].Length} values, but needs at least {fewest}", $"groups[{i}]");
        }
    }

    private static void CheckEachVaries(ReadOnlySpan<double[]> groups)
    {
        for (var i = 0; i < groups.Length; i++)
        {
            if (Rounding.IsOnlyRounding(groups[i].SampleStandardDeviation(), groups[i].Mean()))
                throw new CalculationException($"groups[{i}] does not vary enough to compare");
        }
    }
}
