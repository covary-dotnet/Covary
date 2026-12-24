using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The time $x$ until several events have come, when events come at a steady rate $b$ and are independent. With a shape
/// $a$, its density is proportional to $x^{a-1} e^{-bx}$. With $a = 1$ it is an <see cref="Exponential"/>, the wait for
/// one event, and with a whole $a$ it is also called an Erlang distribution.
/// </summary>
/// <remarks>
/// Create it with named arguments, as in <c>new Gamma(shape: 3, rate: 2)</c>, because some books and libraries give a
/// scale in place of the rate. The scale is $1 / b$. For probabilities, about 12 digits are right, or 9 for
/// $a = 10^{10}$, where rounding $bx$ costs more.
/// <para>
/// An inverse gamma with a shape $a$ and a scale $b$, the posterior of an unknown variance, is $1 / x$ for an $x$ from
/// $\mathrm{Gamma}(a, b)$. So its <c>Quantile(p)</c> is <c>1 / Quantile(1 - p)</c>.
/// </para>
/// </remarks>
public sealed record Gamma : IContinuousDistribution
{
    // a gamma with this shape is as good as normal, and Fit would have only 6 digits left
    private const double LargestFittedShape = 1e8;

    /// <param name="shape">The number of events to wait for. Must be above 0, and need not be whole.</param>
    /// <param name="rate">
    /// The average number of events per unit of time. Must be above 0. In a posterior for an unknown rate of events, it
    /// is the time they were counted for: 17 calls in 5 hours, after a prior worth 2 calls in 1 hour, give
    /// <c>Gamma(2 + 17, 1 + 5)</c>.
    /// </param>
    public Gamma(double shape, double rate)
    {
        CheckPositive(shape, nameof(shape));
        CheckPositive(rate, nameof(rate));

        Shape = shape;
        Rate = rate;
    }

    /// <summary>Fits by maximum likelihood: no other shape and rate make the values more likely.</summary>
    /// <param name="values">
    /// Independent times above 0. If you leave out waits that are not over yet, the others are too short on average.
    /// </param>
    /// <remarks>
    /// Few values give a shape that is too large: typically twice the true one for 3 values, and 1.2 times for 10.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary, or by less than about 0.01% of their size. Such values suit a normal distribution.
    /// </exception>
    public static Gamma Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        CheckPositive(values, nameof(values));

        // for each value, the log of the density is
        // shape * log(rate) - log(gamma(shape)) + (shape - 1) * log(x) - rate * x
        // added up, its derivative with respect to the rate is 0 at rate = shape / mean. That with respect to the shape
        // has digamma, the derivative of log(gamma(shape)), and with this rate it is 0 where
        // log(shape) - digamma(shape) = log(mean) - mean of the logs
        // the right side is 0 for equal values, and grows with their spread. Subtract before adding up, because the
        // logs are often far larger than the gap between them
        var mean = values.Mean();
        var logOfMean = Math.Log(mean);
        var sumOfGaps = 0.0;
        foreach (var value in values) sumOfGaps += logOfMean - Math.Log(value);
        var gap = sumOfGaps / values.Length;

        if (gap < 0.5 / LargestFittedShape)
            throw new CalculationException("values do not vary enough to fit a gamma distribution");

        // the left side is between 1 / (2 * shape) and 1 / shape, so the shape is between 0.5 / gap and 1 / gap
        // look a little further on both sides, because rounding can move it past an end
        var shape = Root.Between(
            shape => Math.Log(shape) - GammaFunction.Digamma(shape) - gap, 0.4 / gap, 1.1 / gap);

        return new Gamma(shape, Exponential.RateFor(shape, mean));
    }

    /// <summary>The shape $a$. If it is whole, it is the number of events to wait for.</summary>
    public double Shape { get; }

    /// <summary>The rate $b$, the average number of events in one unit of time.</summary>
    public double Rate { get; }

    /// <summary>The mean, $a / b$.</summary>
    // for a whole shape, the time is the sum of that many independent exponential waits
    // so the mean and the variance are those of one wait, 1 / rate and 1 / rate^2, added up shape times
    public double Mean => Shape / Rate;

    /// <summary>The variance, $a / b^2$.</summary>
    public double Variance => Mean / Rate;

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at 0 for a
    /// shape below 1.
    /// </summary>
    public double Density(double x)
    {
        // density = rate * (rate * x)^(shape - 1) * exp(-rate * x) / gamma(shape)
        // for a shape of 1 this leaves rate * exp(-rate * x), the density of one wait
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below 0.</summary>
    public double LogDensity(double x)
    {
        var time = Rate * x; // measured so that events come at a rate of 1. It can overflow where x does not
        if (x < 0 || double.IsPositiveInfinity(time)) return double.NegativeInfinity;

        // at 0 the power in Density is infinite for a shape below 1, 1 for a shape of 1, and 0 above that
        if (x == 0) return Math.Log(Rate * Math.Pow(0, Shape - 1));

        // time can also round to 0 where x does not, or lose digits close to it
        // exp(-time) is 1 there, so only the power is left
        if (!double.IsNormal(time))
            return Shape * Math.Log(Rate) + (Shape - 1) * Math.Log(x) - GammaFunction.Log(Shape);

        return GammaFunction.LogDensityTimesX(Shape, time) - Math.Log(x);
    }

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // the slope of (shape - 1) * log(x) - rate * x, which is 0 at the peak, (shape - 1) / rate
        return WithSlope(x, LogDensity(x.Value), SlopeOfPower(x.Value, Shape - 1) - Rate);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= 0) return 0;

        // the area under the density to the left of x, with time measured so that events come at a rate of 1
        return GammaFunction.RegularizedLower(Shape, Rate * x);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= 0) return 1;

        // 1 - CumulativeProbability(x) would lose a small answer
        return GammaFunction.RegularizedUpper(Shape, Rate * x);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. At 2 events an
    /// hour, <c>Quantile(0.95)</c> for a shape of 3 is 3.15: the third event comes within 3.15 hours 95% of the time.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        // work at a rate of 1, where the mean is the shape, and start from there. The smaller side keeps its digits
        double DensityTimesX(double x) => Math.Exp(GammaFunction.LogDensityTimesX(Shape, x));
        var x = probability <= 0.5
            ? Quantiles.Find(probability, Shape, x => GammaFunction.RegularizedLower(Shape, x), DensityTimesX)
            : Quantiles.FindFromAbove(
                1 - probability, Shape, x => GammaFunction.RegularizedUpper(Shape, x), DensityTimesX);

        return x / Rate;
    }

    public double Sample(Random random) => Math.Exp(LogSample(random, Shape)) / Rate;

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>
    /// The log of a draw at a rate of 1. For a shape near 0 most draws are too close to 0 for a double, and their logs
    /// are not.
    /// </summary>
    internal static double LogSample(Random random, double shape)
    {
        // a draw for shape + 1, times u^(1 / shape) with u uniform between 0 and 1, is a draw for the shape
        // NextDouble can return 0 but never 1, so 1 - NextDouble() keeps log(0) out
        if (shape < 1) return LogSample(random, shape + 1) + Math.Log(1 - random.NextDouble()) / shape;

        // rejection sampling, by Marsaglia and Tsang (2000): the cube root of a gamma is nearly normal
        // so draw x = d * v, where v = (1 + z / root(9 * d))^3, z is a standard normal and d = shape - 1/3
        // the true density at x, divided by the one that these draws have, is a constant times
        // exp(z^2 / 2 + d - d * v + d * log(v)). That is 1 at z = 0 and less elsewhere, so keep x with that probability
        var d = shape - 1 / 3.0;

        while (true)
        {
            var z = Normal.Standard.Sample(random);
            var root = 1 + z / Math.Sqrt(9 * d);
            if (root <= 0) continue;

            var v = root * root * root;
            var logKeep = z * z / 2 + d - d * v + d * Math.Log(v);
            if (Math.Log(1 - random.NextDouble()) <= logKeep) return Math.Log(d * v);
        }
    }
}
