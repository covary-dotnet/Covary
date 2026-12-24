using Covary.Numerics.Calculus;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A value $x$ above 0 whose natural log has a normal distribution, $\log x \sim N(\mu, \sigma^2)$, such as an income
/// or the size of a grain of sand. It comes from multiplying many independent factors, as a normal comes from adding
/// many terms.
/// </summary>
/// <remarks>
/// Create it from the distribution of its log: <c>new LogNormal(Normal.FromStandardDeviation(0, 0.5))</c>. A value with
/// a mean of $m$ and a standard deviation of $s$ has $\sigma^2 = \log(1 + (s / m)^2)$ and
/// $\mu = \log m - \sigma^2 / 2$. For probabilities, about 12 digits are right, or 8 for $\sigma = 10^{-6}$, where
/// rounding $\log x$ costs more.
/// </remarks>
public sealed record LogNormal : IContinuousDistribution
{
    /// <param name="log">The distribution of the natural log of the value.</param>
    public LogNormal(Normal log)
    {
        ArgumentNullException.ThrowIfNull(log);

        Log = log;
    }

    /// <summary>Fits by maximum likelihood: no other log-normal makes the values more likely.</summary>
    /// <param name="values">Independent values above 0, at least two that differ.</param>
    /// <exception cref="CalculationException">
    /// The logs of the values do not vary by more than rounding, which is about $10^{-15}$ for values near 1.
    /// </exception>
    public static LogNormal Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        CheckPositive(values, nameof(values));

        // the density of a value is that of its log, divided by the value. The parameters do not change that divisor,
        // so those that make the logs most likely also make the values most likely
        var logs = new double[values.Length];
        for (var i = 0; i < logs.Length; i++) logs[i] = Math.Log(values[i]);

        // rounding a value by 1e-16 of its size moves its log by 1e-16, even if the log is close to 0
        if (Rounding.IsOnlyRounding(logs.PopulationStandardDeviation(), Math.Max(1, Math.Abs(logs.Mean()))))
            throw new CalculationException("values do not vary enough to fit a log-normal distribution");

        return new LogNormal(Normal.Fit(logs));
    }

    /// <summary>The distribution of the natural log of the value.</summary>
    public Normal Log { get; }

    /// <summary>The mean, $e^{\mu + \sigma^2 / 2}$.</summary>
    // the average of exp(y), where the log y has mean m and variance v. Completing the square,
    // exp(y) * exp(-(y - m)^2 / (2v)) = exp(m + v / 2) * exp(-(y - m - v)^2 / (2v))
    // which is the bell of another normal, that integrates to 1, times exp(m + v / 2)
    public double Mean => Math.Exp(Log.Mean + Log.Variance / 2);

    /// <summary>The variance, $(e^{\sigma^2} - 1)\,e^{2\mu + \sigma^2}$.</summary>
    // x^2 = exp(2y), and 2y is normal with twice the mean and 4 times the variance
    // variance = average of the squares - square of the average = exp(2m + 2v) - exp(2m + v) = mean^2 * (exp(v) - 1)
    public double Variance => Mean * Mean * ExpMinusOne(Log.Variance);

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>The probability density function: probability per unit of $x$, so it can be above 1.</summary>
    /// <exception cref="CalculationException">The variance is 0, so there is no density.</exception>
    public double Density(double x) => Math.Exp(LogDensity(x));

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity up to 0.</summary>
    /// <exception cref="CalculationException">The variance is 0, so there is no density.</exception>
    public double LogDensity(double x)
    {
        if (x <= 0) return double.NegativeInfinity;

        // when x moves by a little, log(x) moves by 1 / x times that, so density(x) = density of the log / x
        return Log.LogDensity(Math.Log(x)) - Math.Log(x);
    }

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // the slope of the normal at log(x), and of the -log(x) beside it. log(x) changes by 1 / x for each 1 of x
        var slopeOfLog = (Log.Mean - Math.Log(x.Value)) / Log.Variance;

        return WithSlope(x, LogDensity(x.Value), (slopeOfLog - 1) / x.Value);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => x <= 0 ? 0 : Log.CumulativeProbability(Math.Log(x));

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x) => x <= 0 ? 1 : Log.ProbabilityAbove(Math.Log(x));

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it.
    /// <c>Quantile(0.5)</c> is $e^\mu$, which is below the mean.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        return probability == 0 ? 0 : Math.Exp(Log.Quantile(probability));
    }

    public double Sample(Random random) => Math.Exp(Log.Sample(random));

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
