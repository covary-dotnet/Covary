using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A bell with heavier tails than a <see cref="Normal"/>. Its cumulative distribution function is the S-shaped logistic
/// function (sigmoid), $1 / (1 + e^{-z})$ with $z = (x - \mu) / s$ for a mean $\mu$ and a scale $s$, which logistic
/// regression and the Elo rating of chess players use for a probability.
/// </summary>
/// <remarks>
/// The scale $s$ is not the standard deviation, which is $\pi / \sqrt{3} \approx 1.81$ times as large. For
/// probabilities, about 12 digits are right.
/// </remarks>
public sealed record Logistic : IContinuousDistribution
{
    /// <param name="mean">The mean, which is also the median and the peak. Often called the location.</param>
    /// <param name="scale">
    /// Above 0. One scale above the mean, the odds of being lower are $e \approx 2.72$ to 1.
    /// </param>
    public Logistic(double mean, double scale)
    {
        CheckFinite(mean, nameof(mean));
        CheckPositive(scale, nameof(scale));

        Mean = mean;
        Scale = scale;
    }

    public double Mean { get; }

    /// <summary>The scale $s$. The standard deviation is about 1.81 times as large.</summary>
    public double Scale { get; }

    /// <summary>The variance, $\pi^2 s^2 / 3$.</summary>
    // for a scale of 1, the density at a distance z is exp(-z) - 2 * exp(-2z) + 3 * exp(-3z) - ..., and the area under
    // z^2 * k * exp(-k * z) is 2 / k^2. Both sides together give 4 * (1 - 1/4 + 1/9 - 1/16 + ...) = 4 * pi^2 / 12
    public double Variance => Math.PI * Math.PI / 3 * Scale * Scale;

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    public double Density(double x)
    {
        // density = p * (1 - p) / scale, where p = CumulativeProbability(x)
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    public double LogDensity(double x)
    {
        // with z on the far side of the mean, p * (1 - p) = exp(-z) / (1 + exp(-z))^2
        var z = Math.Abs(x - Mean) / Scale;

        return -z - 2 * LogOnePlus(Math.Exp(-z)) - Math.Log(Scale);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => Sigmoid((x - Mean) / Scale);

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        // the curve is the same on both sides of the mean. 1 - CumulativeProbability(x) would lose a small answer
        return Sigmoid((Mean - x) / Scale);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a mean of 0 and
    /// a scale of 1, it is the log of the odds (logit), $\log(p / (1 - p))$ for a probability $p$.
    /// </summary>
    /// <param name="probability">Above 0 and below 1, because there is no smallest or largest value.</param>
    public double Quantile(double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));

        return Mean + Scale * Math.Log(probability / (1 - probability));
    }

    public double Sample(Random random)
    {
        // inverse transform sampling: draw a probability uniformly from the lower half, and then a side
        // NextDouble can return 0 but never 1, so 1 - NextDouble() is never 0
        var below = Quantile((1 - random.NextDouble()) / 2);

        return random.NextDouble() < 0.5 ? below : 2 * Mean - below;
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    private static double Sigmoid(double z) => 1 / (1 + Math.Exp(-z));
}
