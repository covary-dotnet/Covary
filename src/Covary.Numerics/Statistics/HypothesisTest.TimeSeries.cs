using Covary.Numerics.Distributions;
using Covary.Numerics.Signals;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

public static partial class HypothesisTest
{
    /// <summary>
    /// The Ljung-Box test for autocorrelation: whether each value in time depends on the ones before it, or all are
    /// only noise. Use it on the residuals of a fit, whose intervals are too narrow if neighbours are alike.
    /// </summary>
    /// <param name="values">At equal steps in time, such as <c>LinearRegression.Residuals</c>.</param>
    /// <param name="lags">
    /// How many steps back to look. Start with 10, or two periods if there is a season, but at most a fifth of the
    /// values (Hyndman and Athanasopoulos, Forecasting: Principles and Practice).
    /// </param>
    /// <returns>$Q$, which grows with the autocorrelation at every lag, and its approximate p-value.</returns>
    /// <remarks>
    /// To see which lag it is, plot <see cref="CrossCorrelation.Between"/> of the values with themselves. Noise mostly
    /// stays within $2 / \sqrt{n}$ of 0. A large p-value does not show that the values are independent, because they
    /// can depend on each other without being correlated. If the residuals of a line are related, the remarks of
    /// <see cref="Regression.LinearRegression"/> say what to do.
    /// <para>
    /// The p-value is a little too small for few values. It is far too small if the fit is flexible enough to follow
    /// some of the noise, such as a curve with many parameters or a Gaussian process with a short length scale.
    /// </para>
    /// <para>
    /// For the residuals of an ARIMA model the p-value is too large. Use
    /// <c>new ChiSquared(lags - c).ProbabilityAbove(Statistic)</c> then, for its $c$ autoregressive and moving average
    /// coefficients.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// The values do not vary: their population standard deviation is at most 1e-15 of their mean.
    /// </exception>
    public static HypothesisTestResult<ChiSquared> LjungBox(ReadOnlySpan<double> values, int lags)
    {
        CheckValues(values, nameof(values));
        ArgumentOutOfRangeException.ThrowIfLessThan(lags, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(lags, values.Length);
        if (Rounding.IsOnlyRounding(values.PopulationStandardDeviation(), values.Mean()))
            throw new CalculationException("values do not vary enough to have an autocorrelation");

        // Q = sum_k(r_k^2 / variance_k), where r_k is the autocorrelation at lag k
        // for noise, r_k is roughly normal with a mean of 0 and variance_k = (n - k) / (n * (n + 2))
        double n = values.Length;
        var autocorrelation = CrossCorrelation.Between(values, values).Values;
        var q = 0.0;
        for (var k = 1; k <= lags; k++)
        {
            // lag 0 is in the middle, at n - 1
            var r = autocorrelation[values.Length - 1 + k];
            q += r * r * n * (n + 2) / (n - k);
        }

        return AboveChiSquared(q, lags);
    }
}
