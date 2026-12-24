using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>Finds how much a statistic varies from sample to sample, by drawing from the sample at hand.</summary>
public static class Bootstrap
{
    /// <summary>
    /// A confidence interval for any statistic, such as a median or a ratio, without assuming a shape for the
    /// population. For a mean, <c>ConfidenceInterval.ForMean</c> is better.
    /// </summary>
    /// <param name="sample">At least two independent observations. If each has several parts, make T hold them.</param>
    /// <param name="statistic">Such as <c>x => x.Median()</c>. It must not keep the array, which is used again.</param>
    /// <param name="confidence">How often such intervals contain the true value, such as 0.95.</param>
    /// <param name="random">The same seed gives the same interval.</param>
    /// <param name="resamples">
    /// How many samples to draw: at least 2 / (1 - confidence), and many more for ends that hardly depend on the seed.
    /// </param>
    /// <remarks>
    /// The confidence is approximate, and a small sample gives intervals that are too narrow: with 10 normal values,
    /// 95% intervals contain the true standard deviation only 81% of the time. More resamples do not help. It fails for
    /// a maximum, a minimum, a quantile close to one, or a count of different values, because no resample has a value
    /// that is not in the sample. If most values are equal, their median can be the same in nearly every resample, and
    /// then both ends are that median.
    /// <para>
    /// This is the bias-corrected percentile method (BC). SciPy uses BCa by default, which gives other ends, because it
    /// also corrects for skew.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Every resample gives the same, to within $10^{-15}$ of it, so nothing shows how far off it may be. A share of 0 does
    /// that, and so does the median of ratings that are nearly all 5, which may well be right. Or the statistic of the
    /// sample or of a resample is not finite, or that of a resample throws one of these, such as a correlation when one
    /// pair was drawn every time. With more values that is rare. Or every resample gives less than the sample, or every
    /// one more.
    /// </exception>
    public static ConfidenceInterval ConfidenceIntervalFor<T>(
        ReadOnlySpan<T> sample,
        Func<T[], double> statistic,
        double confidence,
        Random random,
        int resamples = 10_000)
    {
        if (sample.Length < 2) throw new ArgumentException("At least two values are required", nameof(sample));
        ArgumentNullException.ThrowIfNull(statistic);
        CheckInsideZeroToOne(confidence, nameof(confidence));

        // 95% leaves out 2.5% beyond each end, which is one resample in 40. With fewer, the ends would only be the
        // smallest and the largest. The 1e-9 is for rounding, as 2 / (1 - 0.9999) is a little over 20,000
        var needed = Math.Ceiling(2 / (1 - confidence) * (1 - 1e-9));
        if (resamples < needed)
            throw new ArgumentOutOfRangeException(
                nameof(resamples), resamples, $"A confidence of {confidence} needs at least {needed} resamples");

        var ofSample = statistic(sample.ToArray());
        if (!double.IsFinite(ofSample))
            throw new CalculationException($"The statistic of the sample is {ofSample}, but must be finite");

        // we cannot draw more samples from the population, so let the sample stand in for it and draw from that
        // draw with replacement, so 1, 2, 9 may give 2, 9, 9. Otherwise every resample would be the sample
        var resample = new T[sample.Length];
        var estimates = new double[resamples];
        for (var i = 0; i < resamples; i++)
        {
            random.GetItems(sample, resample);

            var estimate = StatisticOf(resample, statistic);
            if (!double.IsFinite(estimate))
                throw new CalculationException(
                    $"The statistic of a resample is {estimate}, but must be finite. With few values, a " +
                    "resample can draw the same value every time");

            estimates[i] = estimate;
        }

        // if none of 20 waits is over 30 minutes, the share is 0 in every resample. That does not show that it is 0
        if (Rounding.IsOnlyRounding(estimates.Max() - estimates.Min(), ofSample))
            throw new CalculationException(
                $"Every resample gives {ofSample}, as the sample does, so they do not show how far off it may be");

        // the same values in another order can give a mean that differs in the last digits, by about 1e-16 of its size
        // mean - 1000 is small, but has the rounding of 1000. Only the statistic knows that size, so also allow 1e-10
        // of the spread. Only of the middle half, as a resample that barely varies can give a mean / deviation of 1e15
        var spread = estimates.Quantile(0.75) - estimates.Quantile(0.25);
        var rounding = 1e-14 * Math.Abs(ofSample) + 1e-10 * spread;

        // the percentile method takes the middle 95% of the estimates, which leaves out 2.5% on each side
        // but a standard deviation tends to be smaller in a resample than in its sample. The sample came from the
        // population in the same way, so the true value is probably higher still
        // Efron (1981) measures that bias on the scale of a normal, by the share of the estimates below the sample, and
        // moves both ends by twice as much: once for the resamples and once for the sample
        var below = estimates.Count(estimate => estimate < ofSample - rounding);
        var equal = estimates.Count(estimate => Math.Abs(estimate - ofSample) <= rounding);
        var share = (below + equal / 2.0) / resamples;
        if (share is 0 or 1)
            throw new CalculationException(
                $"Every resample gives {(share == 0 ? "more" : "less")} than the sample, {ofSample}, so the bias is " +
                "too large to correct. A bootstrap does not suit such a statistic, as a count of the different " +
                "values, or it needs more resamples");

        var bias = Normal.Standard.Quantile(share);
        var reach = Normal.Standard.Quantile((1 + confidence) / 2);
        double EndAt(double z) => estimates.Quantile(Normal.Standard.CumulativeProbability(2 * bias + z));

        return new ConfidenceInterval(EndAt(-reach), EndAt(reach), confidence);
    }

    private static double StatisticOf<T>(T[] resample, Func<T[], double> statistic)
    {
        try
        {
            return statistic(resample);
        }
        catch (CalculationException error)
        {
            // do not skip this resample. A slope or a correlation fails when the values do not vary, and is wildest
            // when they barely do, so the others alone would look too sure
            throw new CalculationException(
                "The statistic failed on a resample. With few values, a resample can draw the same value every time",
                error);
        }
    }
}
