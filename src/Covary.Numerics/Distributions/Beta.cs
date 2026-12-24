using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.SpecialFunctions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Distributions.LogDensities;
using static Covary.Numerics.SpecialFunctions.SmallArguments;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// A proportion $x$ that is not known exactly, such as how often a coin lands on heads. Its density is proportional to
/// $x^{a-1} (1 - x)^{b-1}$. From a uniform prior, where every $x$ is equally likely, 7 successes and 3 failures give
/// the posterior $\mathrm{Beta}(7 + 1, 3 + 1)$.
/// </summary>
/// <remarks>
/// For an $x$ between two other ends, $l$ and $u$, use it for $(x - l) / (u - l)$, and divide its density by $u - l$.
/// For probabilities, about 12 digits are right, 11 for parameters of a million and 7 for $10^{16}$. For a parameter
/// below 0.1, a small probability is only right to about 13 decimal places. If both are above a million, neither can be
/// above $10^{20}$.
/// </remarks>
public sealed record Beta : IContinuousDistribution
{
    // with a and b both above this, a beta is as good as normal, and Fit would have fewer than 7 digits left
    private const double LargestFittedParameter = 1e8;

    // from here on, the first term that DigammaChange leaves out, 1 / (120 * x^4), is below 1e-14
    private const double LargeParameter = 1_000;

    /// <param name="a">Above 0. Often called $\alpha$. A larger $a$ moves $x$ towards 1.</param>
    /// <param name="b">Above 0. Often called $\beta$. A larger $b$ moves $x$ towards 0.</param>
    public Beta(double a, double b)
    {
        CheckPositive(a, nameof(a));
        CheckPositive(b, nameof(b));

        A = a;
        B = b;
    }

    /// <summary>Fits by maximum likelihood: no other $a$ and $b$ make the values more likely.</summary>
    /// <param name="values">
    /// Independent shares above 0 and below 1, at least two that differ. Shares of exactly 0 or 1 are refused, because
    /// their density is 0 or infinite for almost every beta.
    /// </param>
    /// <remarks>
    /// Few values give an $a$ and $b$ that are too large: typically twice the true ones for 3 values, and 1.2 times for
    /// 10.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary, or by so little that $a$ and $b$ would both be above about $10^8$. Such values suit a
    /// normal distribution.
    /// </exception>
    public static Beta Fit(ReadOnlySpan<double> values)
    {
        CheckValues(values, nameof(values));

        var logs = new double[values.Length];
        var logsOfRest = new double[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            if (values[i] is not (> 0 and < 1))
                throw new ArgumentException(
                    $"values[{i}] is {values[i]}, but must be above 0 and below 1", nameof(values));

            logs[i] = Math.Log(values[i]);
            logsOfRest[i] = LogOnePlus(-values[i]);
        }

        var meanLog = logs.Mean();
        var meanLogOfRest = logsOfRest.Mean();

        // start from the a and b that have the mean and the variance of the values, where
        // variance = mean * (1 - mean) / (a + b + 1). With some values near 0 and the rest near 1, a + b is close to 0,
        // and can round to 0
        var mean = values.Mean();
        var sum = Math.Max(mean * (1 - mean) / values.PopulationVariance() - 1, 0.001);
        if (Math.Min(mean, 1 - mean) * sum > LargestFittedParameter)
            throw new CalculationException("values do not vary enough to fit a beta distribution");

        // the log of the density is (a - 1) * log(x) + (b - 1) * log(1 - x) - log(beta(a, b))
        // where beta(a, b) = gamma(a) * gamma(b) / gamma(a + b). So the derivatives with respect to a and b are 0 at
        // digamma(a) - digamma(a + b) = mean of log(x), and digamma(b) - digamma(a + b) = mean of log(1 - x)
        Vector<Dual> Derivatives(Vector<Dual> logParameters)
        {
            var (a, b) = (Dual.Exp(logParameters[0]), Dual.Exp(logParameters[1]));

            return [DigammaChange(a, b) - meanLog, DigammaChange(b, a) - meanLogOfRest];
        }

        // solve for the logs of a and b, because a and b must stay above 0
        var solution = Root.Near(
            Derivatives, initial: [Math.Log(mean * sum), Math.Log((1 - mean) * sum)]);

        return new Beta(Math.Exp(solution[0]), Math.Exp(solution[1]));
    }

    /// <summary>The parameter $a$. From a uniform prior, it is the number of successes plus 1.</summary>
    public double A { get; }

    /// <summary>The parameter $b$. From a uniform prior, it is the number of failures plus 1.</summary>
    public double B { get; }

    /// <summary>The mean, $a / (a + b)$.</summary>
    public double Mean => A / (A + B);

    /// <summary>The variance, $ab / ((a + b)^2 (a + b + 1))$.</summary>
    // the more there is behind the share, in a + b, the more certain it is. Beta(8, 4) has a mean of 2/3 and a
    // variance of 2/3 * 1/3 / 13 = 0.017. Beta(80, 40) has the same mean, and a variance of 0.0018
    public double Variance => Mean * (B / (A + B)) / (A + B + 1);

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at 0 for $a$
    /// below 1, and at 1 for $b$ below 1.
    /// </summary>
    public double Density(double x)
    {
        // density = x^(a - 1) * (1 - x)^(b - 1) / beta(a, b), where beta(a, b) makes it integrate to 1
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where that rounds to 0. It is minus infinity outside 0 to 1.</summary>
    public double LogDensity(double x)
    {
        if (x < 0 || x > 1) return double.NegativeInfinity;

        // at 0 the power of x is infinite for an a below 1, 1 for an a of 1, and 0 above that. beta(1, b) is 1 / b
        if (x == 0) return Math.Log(B * Math.Pow(0, A - 1));
        if (x == 1) return Math.Log(A * Math.Pow(0, B - 1));

        return BetaFunction.LogDensityTimesBothSides(A, B, x, 1 - x) - Math.Log(x * (1 - x));
    }

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x)
    {
        // the slope of (a - 1) * log(x) + (b - 1) * log(1 - x)
        var slope = SlopeOfPower(x.Value, A - 1) - SlopeOfPower(1 - x.Value, B - 1);

        return WithSlope(x, LogDensity(x.Value), slope);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= 0) return 0;
        if (x >= 1) return 1;

        // the area under the density to the left of x
        return BetaFunction.Regularized(A, B, x);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= 0) return 1;
        if (x >= 1) return 0;

        // if x has a Beta(a, b), then 1 - x has a Beta(b, a). 1 - CumulativeProbability(x) would lose a small answer
        return BetaFunction.Regularized(B, A, 1 - x, x);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. For
    /// <c>Beta(8, 4)</c>, <c>Quantile(0.05)</c> is 0.436: the share is above 0.436 with a probability of 95%.
    /// </summary>
    /// <param name="probability">From 0 to 1. 0 gives 0 and 1 gives 1.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToOne(probability, nameof(probability));

        // odds = x / (1 - x), which can be infinite
        return 1 / (1 + 1 / QuantileOdds(A, B, probability, 1 - probability));
    }

    public double Sample(Random random)
    {
        // draw the successes x and the failures y from two gammas with the same rate. The share is x / (x + y)
        // for parameters near 0 both can round to 0, so write it as 1 / (1 + y / x) and work with logs
        var logX = Gamma.LogSample(random, A);
        var logY = Gamma.LogSample(random, B);

        var share = 1 / (1 + Math.Exp(logY - logX));

        // a true share is never 1, where the density can be infinite, but one within 1e-16 of it rounds to 1
        // a new draw instead would make shares near 1 too rare, so take the closest double below it
        // near 0 doubles go down to 5e-324, so only an a below about 0.02 gives draws of 0
        return Math.Min(share, Math.BitDecrement(1.0));
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>digamma(x) - digamma(x + added), with its digits also for an added that is tiny beside x.</summary>
    private static Dual DigammaChange(Dual x, Dual added)
    {
        // a step can go so far that a or b is 0 or infinite. NaN then makes Root.Near try a shorter step
        var sum = x + added;
        if (!(x.Value > 0 && added.Value > 0 && double.IsFinite(sum.Value))) return double.NaN;

        if (x.Value < LargeParameter) return Digamma(x) - Digamma(sum);

        // digamma(x) = log(x) - 1 / (2 * x) - 1 / (12 * x^2) + ... The two digammas nearly cancel for a tiny added, so
        // subtract each term on paper, which leaves nothing to cancel
        var share = added / x;
        var logOfRatio = new Dual(LogOnePlus(share.Value), share.Derivative / (1 + share.Value));

        return -logOfRatio - share / sum * (0.5 + (1 + x / sum) / (12 * x));
    }

    private static Dual Digamma(Dual x) =>
        new(GammaFunction.Digamma(x.Value), GammaFunction.Trigamma(x.Value) * x.Derivative);

    /// <summary>
    /// The odds, x / (1 - x), of the x that has these two probabilities below and above it in a Beta(a, b). They keep
    /// all their digits for an x close to 1.
    /// </summary>
    internal static double QuantileOdds(double a, double b, double below, double above)
    {
        // if x has a Beta(a, b), then 1 - x has a Beta(b, a), with the odds upside down
        if (below > above) return 1 / QuantileOdds(b, a, above, below);

        // on an axis of log(odds) the derivative of the area is density * x * (1 - x)
        // the mean, a / (a + b), has odds of a / b, so start from there
        return Quantiles.Find(
            below,
            start: a / b,
            odds => BetaFunction.Regularized(a, b, 1 / (1 + 1 / odds), 1 / (1 + odds)),
            odds => Math.Exp(BetaFunction.LogDensityTimesBothSides(a, b, 1 / (1 + 1 / odds), 1 / (1 + odds))));
    }
}
