namespace Covary.Numerics.Statistics;

/// <summary>
/// The Kolmogorov distribution: the largest distance between the cumulative probability of a continuous distribution
/// and the share of n values from it up to there. It is the same for every such distribution.
/// </summary>
/// <param name="n">The number of values.</param>
internal sealed class KolmogorovDistribution(int n)
{
    // up to this many values the probabilities are exact without being asked. The time grows with about the square of n
    public const int QuickCount = 1_000;

    /// <summary>The probability of a distance of at least this much.</summary>
    public double ProbabilityAbove(double distance) =>
        n <= QuickCount ? ExactProbabilityAbove(distance) : AsymptoticProbabilityAbove(distance);

    public double AsymptoticProbabilityAbove(double distance)
    {
        // Kolmogorov's limit for many values is 2 * (exp(-2 * x^2) - exp(-8 * x^2) + exp(-18 * x^2) - ...)
        // with x = root(n) * distance. The two small terms are Stephens's correction for a finite n
        var root = Math.Sqrt(n);
        var x = (root + 0.12 + 0.11 / root) * distance;

        // here the limit differs from 1 by less than 1e-12, and the sum would need many terms
        if (x < 0.2) return 1;

        var sum = 0.0;
        for (var k = 1; k <= 30; k++)
        {
            sum += (k % 2 == 1 ? 2 : -2) * Math.Exp(-2 * k * k * x * x);
        }

        return sum;
    }

    public double ExactProbabilityAbove(double distance)
    {
        // the cumulative probabilities of the values are uniform between 0 and 1, whatever the distribution
        // so ask how often n uniform values stray. In order, the kth is too early below k / n - distance, and too late
        // above (k - 1) / n + distance. So fewer than k may lie below the first limit, and at least k below the second
        var limits = new List<(double Position, int Fewest, int Most)>();
        for (var k = 1; k <= n; k++)
        {
            var early = (double)k / n - distance;
            var late = (k - 1.0) / n + distance;
            if (early > 0) limits.Add((early, 0, k - 1));
            if (late < 1) limits.Add((late, k, n));
        }

        limits.Sort();

        // go from limit to limit. chances[j] is the probability of j values so far, without having strayed
        // each of the n - j that are left falls before the next limit with the same probability, so their number is
        // binomial. Adding up what strays, and not what stays, keeps the digits of a small answer
        var chances = new double[n + 1];
        chances[0] = 1;
        var strayed = 0.0;
        var position = 0.0;
        foreach (var (next, fewest, most) in limits)
        {
            var probability = (next - position) / (1 - position);
            var odds = probability / (1 - probability);
            var after = new double[n + 1];
            for (var j = 0; j <= n; j++)
            {
                var chance = chances[j] * Math.Pow(1 - probability, n - j);
                for (var count = j; count <= n && chance > 0; count++)
                {
                    if (count < fewest || count > most) strayed += chance;
                    else after[count] += chance;

                    // from one binomial probability to the next, as in Poisson
                    chance *= (n - count) / (count - j + 1.0) * odds;
                }
            }

            chances = after;
            position = next;
        }

        return Math.Min(strayed, 1);
    }
}
