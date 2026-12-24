using Covary.Numerics.Algebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A draw from one of several normal distributions, picked at random by their weights. The weights add up to 1.
/// </summary>
internal sealed class NormalMixture(double[] weights, Normal[] parts) : IContinuousDistribution
{
    public double Mean => Average(parts, part => part.Mean);

    public double Variance
    {
        get
        {
            // the law of total variance: a part varies around its own mean, and that mean varies from part to part
            var mean = Mean;

            return Average(parts, part => part.Variance + (part.Mean - mean) * (part.Mean - mean));
        }
    }

    public double StandardDeviation => Math.Sqrt(Variance);

    public double Density(double x) => Average(parts, part => part.Density(x));

    public double LogDensity(double x)
    {
        // far out every density rounds to 0, so measure them from the largest
        var logs = parts.Select(part => part.LogDensity(x)).ToArray();
        var largest = logs.Max();
        if (double.IsNegativeInfinity(largest)) return largest;

        return largest + Math.Log(weights.Zip(logs, (weight, log) => weight * Math.Exp(log - largest)).Sum());
    }

    // rounded weights can add up to just above 1
    public double CumulativeProbability(double x) =>
        Math.Min(Average(parts, part => part.CumulativeProbability(x)), 1);

    public double ProbabilityAbove(double x) => Math.Min(Average(parts, part => part.ProbabilityAbove(x)), 1);

    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        // near 1, doubles are too far apart for a deviation of 1e-14, so look for the distance from the mean
        var mean = Mean;
        var centered = parts.Select(part => Normal.FromVariance(part.Mean - mean, part.Variance)).ToArray();

        // below the lowest quantile of the parts, each of them has less than this probability, and so has the mixture
        // rounding can put the answer just outside, so begin a little further out
        var quantiles = centered.Select(part => part.Quantile(probability)).ToArray();
        var (lowest, highest) = (quantiles.Min(), quantiles.Max());
        var room = 1e-6 * StandardDeviation;

        // if all parts have the same quantile, so has the mixture, and there is no range to search
        if (lowest == highest) return mean + lowest;

        // take the smaller side, because a probability close to 1 has lost digits
        var distance = Root.Between(
            x => probability < 0.5
                ? Average(centered, part => part.CumulativeProbability(x)) - probability
                : 1 - probability - Average(centered, part => part.ProbabilityAbove(x)),
            lowest - room,
            highest + room);

        return mean + distance;
    }

    public double Sample(Random random) => parts[new Categorical(weights).Sample(random)].Sample(random);

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    private double Average(Normal[] of, Func<Normal, double> value) =>
        weights.Zip(of, (weight, part) => weight * value(part)).Sum();
}
