using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Tests.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// Random draws, against the share of them that should lie up to a value. Each problem has its own settings and seed,
/// and <see cref="Bias"/> adds up the problems of a distribution, which shows a much smaller fault than one of them.
/// </summary>
public class SampleRules
{
    private const int Draws = 1_000;

    // tests with values from outside hold CumulativeProbability, and most ways to draw do not use it
    [Fact]
    public void Sample_FromAContinuousDistribution_FollowsItsCumulativeProbability()
    {
        var bias = new Bias();
        Property.ForAll(DistributionRules.Distribution, Bias.Seed, (drawn, seed) =>
        {
            var distribution = drawn.Distribution;
            var draws = distribution.Sample(new PhiloxRandom(seed), Draws);

            var name = distribution.GetType().Name;
            Property.Collect("distribution", name);
            bias.Add(name, draws, distribution.Quantile, distribution.CumulativeProbability);
        }).CheckOn(800, turns: 2);

        bias.AssertNone();
    }

    [Fact]
    public void Sample_OfAWholeNumber_FollowsTheRatiosOfItsProbabilities()
    {
        var bias = new Bias();
        Property.ForAll(Counts, Bias.Seed, (counts, seed) =>
        {
            Property.Collect("distribution", counts.Kind);
            Property.Cover(counts.P is < 0.1 or > 0.9, 20, "a probability near 0 or 1");

            var (sample, smallest, weights) = Described(counts);
            var draws = sample(new PhiloxRandom(seed), Draws);
            AssertFollows(bias, counts.Kind, draws, smallest, weights);
        }).CheckOn(200, turns: 2);

        bias.AssertNone();
    }

    // a distribution in many dimensions is fixed by its shadows on every line, as Cramer and Wold found in 1936
    [Fact]
    public void Sample_InManyDimensions_IsRightInEveryDirection()
    {
        var bias = new Bias();
        Property.ForAll(Clouds, Bias.Seed, (cloud, seed) =>
        {
            Property.Collect("distribution", cloud.Kind);
            Property.Cover(cloud.Narrow < 1, 20, "almost singular");

            var random = new PhiloxRandom(seed);
            var (draw, expected) = AlongOneLine(cloud);
            double[] draws = [.. Enumerable.Range(0, Draws).Select(_ => draw(random))];
            bias.Add(cloud.Kind, draws, expected.Quantile, expected.CumulativeProbability);
        }).CheckOn(200, turns: 2);

        bias.AssertNone();
    }

    /// <summary>The settings of a distribution of whole numbers, of which each kind takes what it needs.</summary>
    private sealed record Count(string Kind, int N, int K, int M, double P, double A, double B);

    private static Generator<Count> Counts { get; } = Generate.Build(
        Generate.Elements(
            "Bernoulli", "Binomial", "Poisson", "Geometric", "NegativeBinomial", "Hypergeometric", "BetaBinomial",
            "DiscreteUniform", "Categorical", "Multinomial"),
        Generate.Between(1, 60),
        Generate.Between(0, 60),
        Generate.Between(0, 60),
        Generate.Build(
            HardNumbers.Positive(-2, -1), Generate.Boolean(), (small, isLarge) => isLarge ? 1 - small : small),
        HardNumbers.Positive(-1, 1),
        HardNumbers.Positive(-1, 1),
        (kind, n, k, m, p, a, b) => new Count(kind, n, Math.Min(k, n), Math.Min(m, n), p, a, b));

    /// <summary>
    /// How to draw, the smallest value, and a weight for it and each one above. A textbook gives the probabilities by
    /// factorials, but P(k + 1) / P(k) is simpler, and the weights only have to be in proportion.
    /// </summary>
    private static (Func<Random, int, int[]> Sample, int Smallest, double[] Weights) Described(Count count)
    {
        var (kind, n, successes, taken, p, a, b) = count;
        var odds = p / (1 - p);
        var fewest = Math.Max(0, taken + successes - n);
        double[] listed = [n, successes, 0, taken, 1];
        var threeOptions = new Multinomial(n, [(1 - p) / 3, p, (1 - p) * 2 / 3]);

        return kind switch
        {
            "Bernoulli" => (new Bernoulli(p).Sample, 0, [1 - p, p]),
            "Binomial" => (new Binomial(n, p).Sample, 0, Weights(k => (n - k) / (k + 1.0) * odds)),
            "Poisson" => (new Poisson(a).Sample, 0, Weights(k => a / (k + 1))),
            "Geometric" => (Geometric.CountingTrials(p).Sample, 1, Weights(_ => 1 - p)),
            "NegativeBinomial" => (
                NegativeBinomial.CountingFailures(a, p).Sample, 0, Weights(k => (k + a) / (k + 1) * (1 - p))),
            "Hypergeometric" => (new Hypergeometric(n, successes, taken).Sample, fewest, Weights(
                k => (successes - k) * (taken - k) / ((k + 1.0) * (n - successes - taken + k + 1)), fewest)),
            "BetaBinomial" => (new BetaBinomial(n, new Beta(a, b)).Sample, 0, Weights(
                k => k == n ? 0 : (n - k) * (k + a) / ((k + 1) * (n - k - 1 + b)))),
            "DiscreteUniform" => (new DiscreteUniform(-successes, n).Sample, -successes, Weights(
                k => k < n ? 1 : 0, -successes)),
            "Categorical" => (new Categorical(listed).Sample, 0, listed),

            // each count of a Multinomial is a Binomial
            _ => (
                (random, draws) => [.. Enumerable.Range(0, draws).Select(_ => threeOptions.Sample(random)[1])],
                0,
                Weights(k => (n - k) / (k + 1.0) * odds))
        };
    }

    private static double[] Weights(Func<int, double> ratio, int smallest = 0)
    {
        // up to where the rest is too small to count. The largest weight is below 1e200 for these settings
        var weights = new List<double> { 1 };
        for (var largest = 1.0; weights[^1] > 1e-20 * largest; largest = Math.Max(largest, weights[^1]))
        {
            weights.Add(weights[^1] * ratio(smallest + weights.Count - 1));
        }

        return [.. weights];
    }

    private static void AssertFollows(Bias bias, string part, int[] draws, int smallest, double[] weights)
    {
        var total = weights.Sum();
        var sum = 0.0;
        double[] cumulative = [.. weights.Select(weight => (sum += weight) / total)];
        Assert.All(draws, draw => Assert.True(
            draw >= smallest && draw - smallest < weights.Length && weights[draw - smallest] > 0,
            $"{draw} cannot happen"));

        bias.Add(
            part,
            [.. draws.Select(draw => (double)draw)],
            probability => smallest + Array.FindIndex(cumulative, share => share >= probability),
            x => Math.Min(cumulative[(int)x - smallest], 1));
    }

    /// <summary>One dimension: a row of the root L of a covariance, its unit, and what some kinds need.</summary>
    private sealed record Row(int[] Effects, double Unit, int Direction, double Parameter);

    /// <summary>The covariance is L * L^T, with ones on the diagonal of L. Narrow is the last of them.</summary>
    private sealed record Cloud(string Kind, Row[] Rows, double Narrow, double Freedom);

    private static Generator<Row> Rows { get; } = Generate.Build(
        Generate.Between(-2, 2).Array(4, 4),
        HardNumbers.Unit,
        Generate.Between(-3, 3),
        HardNumbers.Positive(-1, 1),
        (effects, unit, direction, parameter) => new Row(effects, unit, direction, parameter));

    private static Generator<Cloud> Clouds { get; } = Generate.Build(
        Generate.Elements("MultivariateNormal", "Wishart", "InverseWishart", "Dirichlet"),
        Generate.Between(2, 5).SelectMany(n => Rows.Array(n, n)),
        Generate.Elements(1, 0.01),
        HardNumbers.Positive(-1, 1),
        (kind, rows, narrow, freedom) => new Cloud(kind, rows, narrow, freedom));

    /// <summary>One number from each draw, such as a . x, whose distribution is known.</summary>
    private static (Func<Random, double> Draw, IContinuousDistribution Expected) AlongOneLine(Cloud cloud)
    {
        var (rows, size) = (cloud.Rows, cloud.Rows.Length);
        double[] parameters = [.. rows.Select(row => row.Parameter)];
        var root = Matrix<double>.Create(size, size, (i, j) => rows[i].Unit * (
            j < i ? rows[i].Effects[j] : j > i ? 0 : i == size - 1 ? cloud.Narrow : 1));
        var covariance = root * root.Transpose();
        var a = Vector<double>.Create(size, i => (i == 0 ? 1 : rows[i].Direction) / rows[i].Unit);
        double Along(Matrix<double> x) => a.Dot(x * a);
        var variance = Along(covariance);
        var freedom = size - 1 + cloud.Freedom;

        switch (cloud.Kind)
        {
            case "MultivariateNormal":
                var mean = Vector<double>.Create(size, i => rows[i].Unit * parameters[i]);
                var normal = new MultivariateNormal(mean, covariance);
                return (random => a.Dot(normal.Sample(random) - mean) / Math.Sqrt(variance), Normal.Standard);

            case "Wishart":
                // the sum of (a . x)^2 over some points x. In units of the variance of a . x that is a ChiSquared
                var wishart = new Wishart(freedom, covariance);
                return (random => Along(wishart.Sample(random)) / variance, new ChiSquared(freedom));

            case "InverseWishart":
                // the same upside down, with a degree of freedom less for each other dimension
                var inverse = new InverseWishart(freedom, covariance);
                return (random => variance / Along(inverse.Sample(random)), new ChiSquared(freedom - size + 1));

            default:
                // the first share against all the others together
                var shares = new Dirichlet(parameters);
                return (random => shares.Sample(random)[0], new Beta(parameters[0], parameters[1..].Sum()));
        }
    }
}
