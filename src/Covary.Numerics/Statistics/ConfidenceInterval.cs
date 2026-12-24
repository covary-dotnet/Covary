using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// A range, worked out from a sample, for a value that is fixed but unknown, such as the mean of the population. For
/// where the next observation falls, see <see cref="PredictionInterval"/>.
/// </summary>
/// <param name="Lower">The lower end.</param>
/// <param name="Upper">The upper end.</param>
/// <param name="Confidence">
/// How often the method works: 0.95 means that if we drew many samples and made an interval from each, about 95% of
/// them would contain the true value. It is not the probability that this one does.
/// </param>
/// <remarks>
/// For the probability that the value is in a range, use the quantiles of a posterior distribution, such as
/// <see cref="Beta"/> for a proportion. That interval is called a credible interval, and it needs a prior.
/// </remarks>
public readonly record struct ConfidenceInterval(double Lower, double Upper, double Confidence)
{
    /// <summary>
    /// A confidence interval for the mean of the population that these values were drawn from. It is not the range that
    /// most of the values lie in. Needs at least two values.
    /// </summary>
    /// <remarks>
    /// Assumes that the values are independent, and that the population has a normal distribution. For other shapes
    /// the confidence is only approximate, and gets closer with more values.
    /// For pairs, such as each person before and after a treatment, pass the differences: this is then the interval of
    /// <see cref="HypothesisTest.PairedT"/>. For how many values to draw, see <see cref="SampleSize.ForMean"/>.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary: their standard deviation is at most $10^{-15}$ of their mean.
    /// </exception>
    public static ConfidenceInterval ForMean(ReadOnlySpan<double> values, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        var variance = values.SampleVariance();
        var mean = values.Mean();
        if (Rounding.IsOnlyRounding(Math.Sqrt(variance), mean))
            throw new CalculationException("values do not vary enough to show how far off their mean may be");

        // the mean of n values has a variance of only variance / n, as high and low values partly cancel
        // the root of that is the standard error. For a deviation of 10 and 25 values, it is 10 / 5 = 2
        var standardError = Math.Sqrt(variance / values.Length);

        // it is estimated from the sample variance, so it has the same n - 1 degrees of freedom
        return Around(mean, standardError, values.Length - 1, confidence);
    }

    /// <summary>
    /// A confidence interval for the difference between the means of two populations, the first minus the second, such
    /// as how much longer a drug makes people sleep. Needs at least two values from each.
    /// </summary>
    /// <remarks>
    /// It is the interval of Welch's test, so the variances may differ, and it leaves out 0 just when the p-value of
    /// <see cref="HypothesisTest.WelchT"/> is below <c>1 - confidence</c>. The two groups must be independent. For
    /// pairs, see <see cref="ForMean"/>. The assumptions are those of ForMean, for each group.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Neither group varies: both standard deviations are at most 1e-15 of the mean of the group.
    /// </exception>
    public static ConfidenceInterval ForDifferenceOfMeans(
        ReadOnlySpan<double> first, ReadOnlySpan<double> second, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));
        HypothesisTest.CheckGroups(first, second);

        var (standardError, degreesOfFreedom) = HypothesisTest.WelchError(first, second);

        return Around(
            HypothesisTest.DifferenceOfMeans(first, second), standardError, degreesOfFreedom, confidence);
    }

    /// <summary>
    /// The Clopper-Pearson interval for a proportion, such as the share of all customers who would buy again, from the
    /// number who say so and the number asked. The trials must be independent: ask people at random.
    /// </summary>
    /// <remarks>
    /// The interval contains the true share at least as often as the confidence says, for any share and any number of
    /// trials. It is a little wide for that: 95% intervals from 20 trials contain it in 98% of samples on average.
    /// For how many to ask, see <see cref="SampleSize.ForProportion"/>.
    /// </remarks>
    public static ConfidenceInterval ForProportion(int successes, int trials, double confidence)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(trials, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(successes);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(successes, trials);
        CheckInsideZeroToOne(confidence, nameof(confidence));

        return ClopperPearson(successes, trials, confidence);
    }

    /// <summary>The successes need not be whole, so that a sample can be planned from a share.</summary>
    internal static ConfidenceInterval ClopperPearson(double successes, int trials, double confidence)
    {
        // for 95%, the lower end is the share p that gives this many successes or more with a probability of only 2.5%,
        // and the upper end the one that gives this many or fewer. Smaller and larger shares are left out
        // to find them, draw n uniform numbers and call those below p successes. There are k or more if the kth
        // smallest is below p, and that one is a Beta(k, n - k + 1), so the lower end is its quantile
        // the upper end is 1 minus the lower end for the failures
        var leftOut = (1 - confidence) / 2;
        double LowerEnd(double count) => count == 0 ? 0 : new Beta(count, trials - count + 1).Quantile(leftOut);

        return new ConfidenceInterval(LowerEnd(successes), 1 - LowerEnd(trials - successes), confidence);
    }

    /// <summary>
    /// The interval around an estimate that varies normally about the true value. The standard error is its standard
    /// deviation, estimated with these degrees of freedom.
    /// </summary>
    internal static ConfidenceInterval Around(
        double estimate, double standardError, double degreesOfFreedom, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        // (estimate - true value) / standardError would be a standard normal if we knew the standard error exactly
        // it is only estimated, which makes it a StudentT and the interval wider
        // the middle 95% leaves out 2.5% on each side, so it ends at the quantile of (1 + 0.95) / 2 = 0.975
        var criticalValue = new StudentT(degreesOfFreedom).Quantile((1 + confidence) / 2);
        var margin = criticalValue * standardError;

        return new ConfidenceInterval(estimate - margin, estimate + margin, confidence);
    }
}
