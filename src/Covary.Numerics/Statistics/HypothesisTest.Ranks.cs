using System.Numerics.Tensors;
using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

// the tests that use the order of the values, and not their distances
public static partial class HypothesisTest
{
    // up to about these sizes, MannWhitney and WilcoxonSignedRank count every arrangement without being asked. The time
    // that takes grows with the square of the pairs, and with the cube of the differences
    private const int QuickPairs = 10_000;
    private const int QuickDifferences = 500;

    // and if asked, up to these. For more pairs the memory grows fast too, and a double ends at 2^1024 choices of signs
    private const int LargestExactPairs = 50_000;
    private const int LargestExactDifferences = 1_023;

    /// <summary>
    /// The Mann-Whitney $U$ test, or Wilcoxon's rank-sum test: whether the values of one population tend to be larger
    /// than those of another.
    /// </summary>
    /// <returns>
    /// $U$, which counts the pairs of a value from first and a smaller one from second, with ties as half, and a
    /// two-sided p-value. If neither population tends to be larger, $U$ is about half of the pairs.
    /// </returns>
    /// <remarks>
    /// It compares medians only if both populations have the same shape. If the shapes differ, equal medians can give a
    /// small p-value. Only values that are exactly equal are ties, so round yours if a calculation made them.
    /// The p-value is exact up to 10,000 pairs, such as two groups of 100, or up to 50,000 if you ask for that, and
    /// always if a group has only 1 value. Otherwise it comes from a normal curve, which can make small ones far too
    /// large: $1.2 \times 10^{-4}$ instead of $1.1 \times 10^{-10}$ for 5 values near the top of 2,502.
    /// </remarks>
    public static NonparametricTestResult MannWhitney(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second, PValueMethod? method = null)
    {
        CheckValues(first, nameof(first));
        CheckValues(second, nameof(second));

        var ranks = SampleStatistics.Ranks<double>([.. first, .. second], nameof(first));
        var rankSum = TensorPrimitives.Sum(ranks.AsSpan(0, first.Length));

        // on their own, the n values of first have the ranks 1 to n, which add up to n * (n + 1) / 2
        // every smaller value in second raises the rank of a value by 1, so what is left over counts those pairs
        var u = rankSum - first.Length * (first.Length + 1.0) / 2;

        // if every split is equally likely, each value of first has the mean rank (N + 1) / 2 on average
        var distance = Math.Abs(rankSum - first.Length * (ranks.Length + 1.0) / 2);

        // both rank sums add up to a fixed total, so they are equally far from their means. Count the smaller group,
        // which is less work. A single value needs almost none, and that is why 1 is taken off
        var smaller = Math.Min(first.Length, second.Length);
        var larger = Math.Max(first.Length, second.Length);
        var pairs = (smaller - 1.0) * larger;
        var chosen = ExactOrAsymptotic(
            method,
            isQuick: pairs <= QuickPairs,
            canCount: pairs <= LargestExactPairs,
            $"Counting every split of {first.Length} and {second.Length} values would take too long");
        if (chosen == PValueMethod.Exact)
            return new NonparametricTestResult(u, ShareOfSplits(ranks, smaller, distance), chosen);

        // n ranks drawn without replacement from N have a sum with a variance of n * variance * (N - n) / N
        var variance = (double)smaller * larger * ranks.SampleVariance() / ranks.Length;

        return new NonparametricTestResult(u, TwoSidedNormal(distance, variance), chosen);
    }

    /// <summary>
    /// Wilcoxon's signed-rank test of whether the differences <c>first[i] - second[i]</c> are symmetric about 0, such
    /// as one person before and after a treatment. It is <see cref="PairedT"/> without the normal distribution.
    /// </summary>
    /// <returns>
    /// The sum of the ranks of the positive differences, ranked by size, and a two-sided p-value. Pairs of equal values
    /// are left out.
    /// </returns>
    /// <remarks>
    /// To ask only whether first is larger as often as second, use <see cref="Sign"/>. The p-value is exact up to 500
    /// pairs, or up to 1,023 if you ask for that. Otherwise it comes from a normal curve, which makes small ones too
    /// large: for 500 pairs, by about 3% at 0.001.
    /// <para>
    /// Subtract a common start from large whole numbers first, such as microseconds since 1970, because values within
    /// $10^{-15}$ of their size count as equal.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">No pair differs.</exception>
    public static NonparametricTestResult WilcoxonSignedRank(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second, PValueMethod? method = null)
    {
        var differences = NonzeroDifferences(first, second);
        var ranks = SampleStatistics.Ranks<double>([.. differences.Select(Math.Abs)], "differences");

        var positiveSum = ranks.Where((_, i) => differences[i] > 0).Sum();

        // if every sign is equally likely, half of the total rank is positive on average
        var distance = Math.Abs(positiveSum - ranks.Sum() / 2);

        var chosen = ExactOrAsymptotic(
            method,
            isQuick: ranks.Length <= QuickDifferences,
            canCount: ranks.Length <= LargestExactDifferences,
            $"{ranks.Length} differences have more choices of signs than a double can hold");
        if (chosen == PValueMethod.Exact)
            return new NonparametricTestResult(positiveSum, ShareOfSigns(ranks, distance), chosen);

        // a rank that counts with probability 1/2 has a variance of rank^2 / 4, and variances add up
        return new NonparametricTestResult(
            positiveSum, TwoSidedNormal(distance, TensorPrimitives.SumOfSquares(ranks) / 4), chosen);
    }

    /// <summary>
    /// The sign test of whether a positive difference <c>first[i] - second[i]</c> is as likely as a negative one. It
    /// uses only which value of a pair is larger, so it assumes the least of the tests of pairs, and needs the most of
    /// them.
    /// </summary>
    /// <returns>
    /// How many differences are positive, and an exact two-sided p-value. Pairs of equal values are left out.
    /// </returns>
    /// <remarks>
    /// For a one-sided p-value, if you predicted more positive differences, use
    /// <c>NullDistribution.ProbabilityAbove((int)Statistic - 1)</c>. The 1 keeps the count itself in. As in
    /// <see cref="WilcoxonSignedRank"/>, values within $10^{-15}$ of their size count as equal.
    /// </remarks>
    /// <exception cref="CalculationException">No pair differs.</exception>
    public static HypothesisTestResult<Binomial> Sign(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        var differences = NonzeroDifferences(first, second);
        var positive = differences.Count(difference => difference > 0);

        // if both signs are equally likely, they are flips of a fair coin
        return AgainstFairCoin(positive, differences.Length);
    }

    /// <summary>
    /// The Kruskal-Wallis test of whether several groups come from the same population, which notices if the values of
    /// some groups tend to be larger. It shuffles the values between the groups, as <see cref="Permutation"/> does.
    /// </summary>
    /// <returns>
    /// $H$, which is 0 if every group has the same mean rank, and its p-value, at least $1 / (n + 1)$ for $n$ shuffles.
    /// </returns>
    /// <remarks>
    /// A small p-value does not say which group differs. Only values that are exactly equal are ties. SciPy and R
    /// compare $H$ with a chi-squared distribution, which is only close for large groups. For three groups of 5, a
    /// p-value of 0.009 becomes 0.018. To do the same for $k$ groups, use
    /// <c>new ChiSquared(k - 1).ProbabilityAbove(Statistic)</c>.
    /// </remarks>
    /// <exception cref="CalculationException">Every value is the same.</exception>
    public static HypothesisTestResult KruskalWallis(
        ReadOnlySpan<double[]> groups, Random random, int shuffles = 9_999)
    {
        CheckSeveralGroups(groups, fewest: 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(shuffles, 1);

        int[] sizes = [.. groups.ToArray().Select(group => group.Length)];
        var ranks = SampleStatistics.Ranks<double>([.. groups.ToArray().SelectMany(group => group)], nameof(groups));

        // H = sum_groups(size * (mean rank of the group - mean rank)^2) / variance of the ranks
        // without ties the variance is N * (N + 1) / 12, which gives the textbook formula
        var variance = ranks.SampleVariance();
        if (variance == 0) throw new CalculationException("Every value in groups is the same");

        var h = SpreadBetweenGroups(ranks, sizes) / variance;

        // equal spreads can round differently. H is at most N, so 1e-12 leaves room for that
        var pValue = ShareAsExtreme(shuffles, () =>
        {
            random.Shuffle(ranks);

            return SpreadBetweenGroups(ranks, sizes) / variance >= h - 1e-12;
        });

        return new HypothesisTestResult(h, pValue);
    }

    /// <summary>The share of all ways to choose this many ranks whose sum is at least this far from its mean.</summary>
    private static double ShareOfSplits(double[] ranks, int chosen, double distance)
    {
        // ties give half ranks, so count in halves. ways[k][s] is how many choices of k ranks add up to s halves
        // each rank is either left out, or added to a choice of k - 1, so ways[k][s] grows by ways[k - 1][s - rank]
        // for 2 of the ranks 1, 2, 3, 4 the sums 3, 4, 5, 6, 7 have 1, 1, 2, 1, 1 ways
        int[] halves = [.. ranks.Order().Select(rank => (int)(2 * rank))];
        var largestSum = halves.TakeLast(chosen).Sum();

        var ways = new double[chosen + 1][];
        for (var k = 0; k <= chosen; k++) ways[k] = new double[largestSum + 1];
        ways[0][0] = 1;

        // most sums cannot be reached until most ranks are in, so remember the largest one so far for each k
        var largestSoFar = new int[chosen + 1];
        foreach (var rank in halves)
        {
            // from the largest k down, so that no rank is chosen twice
            for (var k = chosen; k >= 1; k--)
            {
                var withoutRank = ways[k - 1].AsSpan(0, largestSoFar[k - 1] + 1);
                var withRank = ways[k].AsSpan(rank, withoutRank.Length);
                Entries.Add(withRank, withoutRank, withRank);

                largestSoFar[k] = Math.Max(largestSoFar[k], largestSoFar[k - 1] + rank);
            }
        }

        return ShareAsFar(ways[chosen], chosen * (ranks.Length + 1.0) / 2, distance);
    }

    /// <summary>
    /// The share of all ways to give each rank a sign, whose sum of positive ranks is at least this far from its mean.
    /// </summary>
    private static double ShareOfSigns(double[] ranks, double distance)
    {
        // count in halves again. A rank is left out or added, so ways[s] grows by ways[s - rank]
        // 1,023 ranks have 2^1023 = 9e307 choices, which a double can still hold
        var total = ranks.Sum();
        var ways = new double[(int)(2 * total) + 1];
        ways[0] = 1;

        var largestSum = 0;
        foreach (var rank in ranks.Select(rank => (int)(2 * rank)))
        {
            // from the largest sum down, so that no rank is added twice
            largestSum += rank;
            for (var sum = largestSum; sum >= rank; sum--) ways[sum] += ways[sum - rank];
        }

        return ShareAsFar(ways, total / 2, distance);
    }

    /// <summary>
    /// The share of the ways whose rank sum is at least this far from the mean. ways[h] belongs to the sum h / 2.
    /// </summary>
    private static double ShareAsFar(double[] ways, double mean, double distance)
    {
        var asFar = 0.0;
        var total = 0.0;
        for (var halves = 0; halves < ways.Length; halves++)
        {
            total += ways[halves];
            if (Math.Abs(halves / 2.0 - mean) >= distance) asFar += ways[halves];
        }

        return asFar / total;
    }

    private static double TwoSidedNormal(double distance, double variance)
    {
        // rank sums move in steps and a normal curve is smooth, so start half a step nearer (continuity correction)
        if (distance <= 0.5) return 1;

        return 2 * Normal.Standard.ProbabilityAbove((distance - 0.5) / Math.Sqrt(variance));
    }

    private static double SpreadBetweenGroups(double[] ranks, int[] sizes)
    {
        var spread = 0.0;
        var start = 0;
        foreach (var size in sizes)
        {
            var distance = TensorPrimitives.Sum(ranks.AsSpan(start, size)) / size - (ranks.Length + 1) / 2.0;
            spread += size * distance * distance;
            start += size;
        }

        return spread;
    }

    /// <summary>The differences first[i] - second[i] that are not 0, in order of size.</summary>
    private static double[] NonzeroDifferences(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        CheckPairs(first, second);

        // each value is rounded by about 1e-16 of its size, so a difference is as uncertain as the values of its pair
        var pairs = new List<(double Difference, double Rounding)>();
        for (var i = 0; i < first.Length; i++)
        {
            var difference = first[i] - second[i];
            var rounding = 1e-15 * Math.Max(Math.Abs(first[i]), Math.Abs(second[i]));
            if (Math.Abs(difference) > rounding) pairs.Add((difference, rounding));
        }

        if (pairs.Count == 0) throw new CalculationException("first and second are equal in every pair");

        // 0.825 - 0.775 and 0.375 - 0.325 should tie, but differ by 6e-17. Give ties the size of the smallest
        pairs.Sort((a, b) => Math.Abs(a.Difference).CompareTo(Math.Abs(b.Difference)));
        var differences = new double[pairs.Count];
        var smallest = (Size: 0.0, Rounding: 0.0);
        for (var i = 0; i < pairs.Count; i++)
        {
            var (difference, rounding) = pairs[i];
            var size = Math.Abs(difference);
            if (size > smallest.Size + Math.Max(smallest.Rounding, rounding)) smallest = (size, rounding);
            differences[i] = Math.CopySign(smallest.Size, difference);
        }

        return differences;
    }
}
