using Covary.Numerics.Algebra;
using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The time until a part fails, when the rate of failures changes with its age: $P(X > x) = e^{-(x / \lambda)^k}$, for
/// a shape $k$ and a scale $\lambda$. The rate falls for $k &lt; 1$, and grows for $k > 1$. With $k = 1$ it is an
/// <see cref="Exponential"/>, and with $k = 2$ a Rayleigh distribution.
/// </summary>
/// <remarks>
/// Create it with named arguments, as in <c>new Weibull(shape: 2, scale: 10)</c>, because the other order compiles too.
/// For probabilities, about 12 digits are right, and for the variance about 10.
/// </remarks>
public sealed record Weibull : IContinuousDistribution
{
    // (x / scale)^shape has this distribution
    private static readonly Exponential Wait = new(1);

    /// <param name="shape">Above 0.</param>
    /// <param name="scale">The time by which $1 - 1 / e$, or 63%, have failed, for any shape. Must be above 0.</param>
    public Weibull(double shape, double scale)
    {
        CheckPositive(shape, nameof(shape));
        CheckPositive(scale, nameof(scale));

        Shape = shape;
        Scale = scale;
    }

    /// <summary>Fits by maximum likelihood: no other shape and scale make the values more likely.</summary>
    /// <param name="values">
    /// Independent times above 0, at least two that differ. If you leave out parts that have not failed yet, the others
    /// are too short on average.
    /// </param>
    /// <remarks>
    /// Few values give a shape that is too large: typically 1.5 times the true one for 3 values, and 1.1 times for 10.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The logs of the values do not vary by more than rounding, which is about $10^{-15}$ for values near 1.
    /// </exception>
    public static Weibull Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));
        CheckPositive(values, nameof(values));

        // dividing every x by the largest keeps x^shape from overflowing
        var largest = values[0];
        foreach (var value in values) largest = Math.Max(largest, value);
        var logs = new double[values.Length];
        for (var i = 0; i < logs.Length; i++) logs[i] = Math.Log(values[i]) - Math.Log(largest);

        if (Rounding.IsOnlyRounding(-logs.Mean(), Math.Max(1, Math.Abs(Math.Log(largest)))))
            throw new CalculationException("values do not vary enough to fit a Weibull distribution");

        var (shape, logScale) = FitLogs(logs);
        return new Weibull(shape, largest * Math.Exp(logScale));
    }

    /// <summary>The most likely shape, and the log of the scale. The largest of the logs has to be 0.</summary>
    internal static (double Shape, double LogScale) FitLogs(double[] logs)
    {
        // add up the logs of the densities. The derivative with respect to the scale is 0 where scale^shape is the mean
        // of x^shape, and with that scale, the one with respect to the shape is 0 where
        // (mean of log(x), weighted by x^shape) - (mean of log(x)) = 1 / shape
        // the weighted mean is at most 0, and so the left side at most this
        var minusMeanLog = -logs.Mean();

        // so the shape is at least 1 / minusMeanLog. The left side grows with the shape, because the weights move to
        // the large values. So 1 / shape is at least the left side at 1 / minusMeanLog. Rounding needs a little room
        // at both ends
        double LeftSide(double shape) => WeightByPower(logs, shape).MeanLog + minusMeanLog;
        var shape = Root.Between(
            shape => LeftSide(shape) - 1 / shape, 0.9 / minusMeanLog, 1.1 / LeftSide(1 / minusMeanLog));

        return (shape, Math.Log(WeightByPower(logs, shape).MeanPower) / shape);
    }

    /// <summary>The shape $k$. Below 1 the rate of failures falls with age, and above 1 it grows.</summary>
    public double Shape { get; }

    /// <summary>The scale $\lambda$. About 63% of the parts fail before this time.</summary>
    public double Scale { get; }

    /// <summary>The mean, $\lambda \Gamma(1 + 1 / k)$.</summary>
    // x = scale * t^(1 / shape), where t is a wait at a rate of 1. The average of t^p is the area under t^p * exp(-t)
    // which is gamma(1 + p)
    public double Mean => Scale * Math.Exp(GammaFunction.Log(1 + 1 / Shape));

    /// <summary>The variance, $\lambda^2 (\Gamma(1 + 2 / k) - \Gamma(1 + 1 / k)^2)$.</summary>
    // variance = average of the squares - square of the average = mean^2 * (gamma(1 + 2u) / gamma(1 + u)^2 - 1)
    // with u = 1 / shape
    public double Variance => Mean * Mean * ExpMinusOne(GammaFunction.LogRatioOfMoments(1 / Shape) / (Shape * Shape));

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at 0 for a
    /// shape below 1.
    /// </summary>
    public double Density(double x)
    {
        // density = shape / scale * (x / scale)^(shape - 1) * exp(-(x / scale)^shape)
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below 0.</summary>
    public double LogDensity(double x)
    {
        if (x < 0 || double.IsPositiveInfinity(x / Scale)) return double.NegativeInfinity; // x / scale can overflow

        // at 0 the power in Density is infinite for a shape below 1, 1 for a shape of 1, and 0 above that
        if (x == 0) return Math.Log(Shape / Scale * Math.Pow(0, Shape - 1));

        var (logScaled, power) = LogAndPower(x);

        return Math.Log(Shape / Scale) + (Shape - 1) * logScaled - power;
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        // 1 - exp(-(x / scale)^shape)
        return x <= 0 ? 0 : Wait.CumulativeProbability(LogAndPower(x).Power);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x) => x <= 0 ? 1 : Wait.ProbabilityAbove(LogAndPower(x).Power);

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For a shape of 2
    /// and a scale of 10 years, <c>Quantile(0.1)</c> is 3.2: one part in ten fails within 3.2 years.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability) => Scale * Math.Pow(Wait.Quantile(probability), 1 / Shape);

    public double Sample(Random random) => Scale * Math.Pow(Wait.Sample(random), 1 / Shape);

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>log(x / scale) and (x / scale)^shape, for x above 0.</summary>
    private (double LogScaled, double Power) LogAndPower(double x)
    {
        // a large shape multiplies the rounding of x / scale. Close to the scale x - scale has none, so take the log of
        // x / scale = 1 + (x - scale) / scale, as in 3.000007 / 3 = 1 + 0.000007 / 3
        var distance = (x - Scale) / Scale;
        if (Math.Abs(distance) < 0.5)
        {
            var log = LogOnePlus(distance);
            return (log, Math.Exp(Shape * log));
        }

        // x / scale can also round to 0 where x does not, or lose digits close to it. Take its log in two parts there
        var scaled = x / Scale;
        var logScaled = double.IsNormal(scaled) ? Math.Log(scaled) : Math.Log(x) - Math.Log(Scale);

        return (logScaled, Math.Pow(scaled, Shape));
    }

    /// <summary>The mean of x^shape, and the mean of log(x) with x^shape as the weights.</summary>
    private static (double MeanPower, double MeanLog) WeightByPower(double[] logs, double shape)
    {
        var sumOfPowers = 0.0;
        var sumOfLogs = 0.0;
        foreach (var log in logs)
        {
            var power = Math.Exp(shape * log);
            sumOfPowers += power;
            sumOfLogs += power * log;
        }

        return (sumOfPowers / logs.Length, sumOfLogs / sumOfPowers);
    }
}
