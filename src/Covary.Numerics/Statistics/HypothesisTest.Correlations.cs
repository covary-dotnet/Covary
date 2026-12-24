using Covary.Numerics.Distributions;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    // the time to count every order grows with the cube of the points, and at 500 the normal curve is close
    private const int LargestExactOrders = 500;

    /// <summary>
    /// Kendall's test of whether $y$ tends to rise, or to fall, as $x$ rises. It uses only the order of the values, so
    /// the relationship can be a curve.
    /// </summary>
    /// <param name="x">At least two values.</param>
    /// <param name="y">As many as $x$, in the same order.</param>
    /// <param name="random">Shuffles $y$ if $x$ or $y$ has ties, and is not used otherwise.</param>
    /// <param name="shuffles">
    /// How often. The time grows with this times the points. 100,000 points with ties take minutes, so take fewer, such
    /// as 999.
    /// </param>
    /// <returns>
    /// Kendall's tau, from <see cref="SampleStatistics.KendallCorrelation"/>, and a two-sided p-value.
    /// </returns>
    /// <remarks>
    /// With ties, the p-value is at least $1 / (n + 1)$ for $n$ shuffles. SciPy and R use a normal curve there, which
    /// can give far too little: 0.025 instead of 0.1 for three points at $(0, 0)$ and three at $(1, 1)$. Without ties,
    /// it is exact up to 500 points, and beyond that it comes from a normal curve, which is then close.
    /// </remarks>
    /// <exception cref="CalculationException">$x$ or $y$ does not vary.</exception>
    public static HypothesisTestResult Kendall(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, Random random, int shuffles = 9_999)
    {
        ArgumentNullException.ThrowIfNull(random);
        ArgumentOutOfRangeException.ThrowIfLessThan(shuffles, 1);

        var pairs = ConcordantPairs.Count(x, y);
        var score = Math.Abs(pairs.Concordant - pairs.Discordant);

        // if x says nothing about y, every order of y is equally likely
        double n = x.Length;
        if (pairs.Concordant + pairs.Discordant < n * (n - 1) / 2)
        {
            var (sameX, shuffledY) = (x.ToArray(), y.ToArray());
            var share = ShareAsExtreme(shuffles, () =>
            {
                random.Shuffle(shuffledY);
                var other = ConcordantPairs.Count<double, double>(sameX, shuffledY);

                return Math.Abs(other.Concordant - other.Discordant) >= score;
            });

            return new HypothesisTestResult(pairs.Tau, share);
        }

        if (x.Length <= LargestExactOrders)
        {
            var fewer = (int)Math.Min(pairs.Concordant, pairs.Discordant);

            return new HypothesisTestResult(pairs.Tau, Math.Min(1, 2 * ShareOfOrders(x.Length, fewer)));
        }

        // the k-th value adds 0 to k - 1 inversions, as in ShareOfOrders, with a variance of (k^2 - 1) / 12
        // each one moves the score by 2, so its variance is 4 * sum_k((k^2 - 1) / 12) = n * (n - 1) * (2 * n + 5) / 18
        var z = score / Math.Sqrt(n * (n - 1) * (2 * n + 5) / 18);

        return new HypothesisTestResult(pairs.Tau, 2 * Normal.Standard.ProbabilityAbove(z));
    }

    /// <summary>The share of all orders of n different values that have at most this many inversions.</summary>
    private static double ShareOfOrders(int n, int mostInversions)
    {
        // put the values in one by one, from the smallest up. The k-th can go in k places, from the end to the front,
        // where it is ahead of 0, 1, ..., k - 1 smaller ones. All are equally likely, so
        // P(d inversions of k values) = (P(d) + P(d - 1) + ... + P(d - k + 1) of k - 1 values) / k
        var probabilities = new double[mostInversions + 1];
        probabilities[0] = 1;
        for (var k = 2; k <= n; k++)
        {
            var before = (double[])probabilities.Clone();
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
