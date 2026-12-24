using Covary.Numerics.Distributions;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    // the time to count every order grows with the cube of the points, and at 500 the normal curve is close
    // if the caller asks for exact, 2,000 take 64 times as long as 500
    private const int QuickOrders = 500;
    private const int LargestExactOrders = 2_000;

    /// <summary>
    /// Kendall's test of whether $y$ tends to rise, or to fall, as $x$ rises. It uses only the order of the values, so
    /// the relationship can be a curve. With ties, the p-value comes from random shuffles of $y$, unless you choose a
    /// method.
    /// </summary>
    /// <param name="x">At least two values.</param>
    /// <param name="y">As many as $x$, in the same order.</param>
    /// <param name="random">Shuffles $y$ for the permutation method, and is not used otherwise.</param>
    /// <param name="shuffles">
    /// How often, for the permutation method. The time grows with this times the points. 100,000 points with ties take
    /// minutes, so take fewer, such as 999.
    /// </param>
    /// <param name="method">
    /// If you pass nothing, Permutation with ties, and without them Exact up to 500 points and then Asymptotic.
    /// </param>
    /// <returns>
    /// Kendall's tau, from <see cref="SampleStatistics.KendallCorrelation"/>, and a two-sided p-value.
    /// </returns>
    /// <remarks>
    /// With $n$ shuffles, the p-value is at least $1 / (n + 1)$. For ties, SciPy and R use the normal curve of
    /// Asymptotic, which can give far too little: 0.025 instead of 0.1 for three points at $(0, 0)$ and three at
    /// $(1, 1)$. Beyond 500 points without ties it is close. Exact is for values without ties, up to 2,000 points.
    /// </remarks>
    /// <exception cref="CalculationException">$x$ or $y$ does not vary.</exception>
    public static NonparametricTestResult Kendall(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        Random random,
        int shuffles = 9_999,
        PValueMethod? method = null)
    {
        ArgumentNullException.ThrowIfNull(random);
        ArgumentOutOfRangeException.ThrowIfLessThan(shuffles, 1);

        var pairs = ConcordantPairs.Count(x, y);
        var score = Math.Abs(pairs.Concordant - pairs.Discordant);

        double n = x.Length;
        var hasTies = pairs.Concordant + pairs.Discordant < n * (n - 1) / 2;
        if (hasTies && method == PValueMethod.Exact)
            throw new ArgumentException(
                "x or y has ties, and the exact count is only for values that all differ. Use Permutation",
                nameof(method));

        // if x says nothing about y, every order of y is equally likely
        if (method == PValueMethod.Permutation || (method is null && hasTies))
        {
            var (sameX, shuffledY) = (x.ToArray(), y.ToArray());
            var share = ShareAsExtreme(shuffles, () =>
            {
                random.Shuffle(shuffledY);
                var other = ConcordantPairs.Count<double, double>(sameX, shuffledY);

                return Math.Abs(other.Concordant - other.Discordant) >= score;
            });

            return new NonparametricTestResult(pairs.Tau, share, PValueMethod.Permutation);
        }

        var chosen = ExactOrAsymptotic(
            method,
            isQuick: x.Length <= QuickOrders,
            canCount: x.Length <= LargestExactOrders,
            $"Counting every order of {x.Length} points would take too long");
        if (chosen == PValueMethod.Exact)
        {
            var fewer = (int)Math.Min(pairs.Concordant, pairs.Discordant);

            return new NonparametricTestResult(
                pairs.Tau, Math.Min(1, 2 * ShareOfOrders(x.Length, fewer)), chosen);
        }

        // the k-th value adds 0 to k - 1 inversions, as in ShareOfOrders, with a variance of (k^2 - 1) / 12
        // each one moves the score by 2, so its variance is 4 * sum_k((k^2 - 1) / 12) = n * (n - 1) * (2 * n + 5) / 18
        var variance = n * (n - 1) * (2 * n + 5) / 18;
        if (hasTies) variance += ChangeFromTies(x, y);

        var z = score / Math.Sqrt(variance);

        return new NonparametricTestResult(pairs.Tau, 2 * Normal.Standard.ProbabilityAbove(z), chosen);
    }

    /// <summary>What ties add to the variance of the score, which is less than 0 (Kendall 1970).</summary>
    private static double ChangeFromTies(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        // t equal values of x take t * (t - 1) * (2 * t + 5) / 18 from the variance, which is that of t points
        // without ties, and u equal values of y do the same. Where both tie, that is too much, so some comes back:
        // sum_t(t * (t - 1)) * sum_u(u * (u - 1)) / (2 * n * (n - 1))
        // + sum_t(t * (t - 1) * (t - 2)) * sum_u(u * (u - 1) * (u - 2)) / (9 * n * (n - 1) * (n - 2))
        double n = x.Length;
        double[] tiesInX = [.. x.ToArray().CountBy(value => value).Select(ties => (double)ties.Value)];
        double[] tiesInY = [.. y.ToArray().CountBy(value => value).Select(ties => (double)ties.Value)];

        static double Pairs(double[] ties) => ties.Sum(t => t * (t - 1));
        static double Triples(double[] ties) => ties.Sum(t => t * (t - 1) * (t - 2));
        static double Variances(double[] ties) => ties.Sum(t => t * (t - 1) * (2 * t + 5)) / 18;

        return Pairs(tiesInX) * Pairs(tiesInY) / (2 * n * (n - 1))
            + Triples(tiesInX) * Triples(tiesInY) / (9 * n * (n - 1) * (n - 2))
            - Variances(tiesInX) - Variances(tiesInY);
    }

    /// <summary>The share of all orders of n different values that have at most this many inversions.</summary>
    private static double ShareOfOrders(int n, int mostInversions)
    {
        // put the values in one by one, from the smallest up. The k-th can go in k places, from the end to the front,
        // where it is ahead of 0, 1, ..., k - 1 smaller ones. All are equally likely, so
        // P(d inversions of k values) = (P(d) + P(d - 1) + ... + P(d - k + 1) of k - 1 values) / k
        var probabilities = new double[mostInversions + 1];
        var before = new double[mostInversions + 1];
        probabilities[0] = 1;
        for (var k = 2; k <= n; k++)
        {
            (before, probabilities) = (probabilities, before);
            var window = 0.0;
            for (var d = 0; d <= mostInversions; d++)
            {
                window += before[d];
                if (d >= k) window -= before[d - k];
                probabilities[d] = window / k;
            }
        }

        return probabilities.Sum();
    }
}
