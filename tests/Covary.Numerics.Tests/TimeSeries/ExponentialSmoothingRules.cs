using Covary.Numerics.Distributions;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;
using Covary.Numerics.TimeSeries;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>
/// Exponential smoothing goes from value to value. <see cref="SmoothingModel"/> is the same model as one large normal
/// distribution, and judges it from what a caller can see: the misses, the forecasts and the intervals.
/// </summary>
public class ExponentialSmoothingRules
{
    [Fact]
    public void Predict_ForAnySeries_IsALineASeasonAndAShareOfEachMiss() =>
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            Property.Cover(series.HasNoErrors, 1, "a line and a season without errors");
            if (series.HasNoErrors)
            {
                var error = Assert.Throws<CalculationException>(() => Fit(series));
                Assert.StartsWith("The values never change", error.Message);
                return;
            }

            var fit = Fit(series);
            var misses = fit.Residuals.ToArray();
            var (values, model, off) = Judge(series, fit);

            // a double is rounded by a share of 1e-16, so near 1e10 by 1e-6. A few hundred sums may lose 100 times that
            var room = 1e-14 * (Math.Abs(series.Values()[0]) + values.Max(Math.Abs));
            Assert.InRange(off, 0, room);
            var share = 1e-6 + room / Math.Sqrt(misses.Average(miss => miss * miss));
            AssertAreWeights(model, share);
            Assert.InRange(model.LeftIn(misses), 0, share);

            // the season is the same a period later, and the trend is what is left. It is 0 if nobody asked for one
            var rise = (fit.Predict(1 + series.Period) - fit.Predict(1)) / series.Period;
            Assert.Equal(rise, fit.Trend, room);
            if (!series.AskForTrend) Assert.Equal(0, fit.Trend);

            var last = 2 * series.Period + 3;
            AssertInterval(first: 1, last: 1, fit.PredictionIntervalAt(1, 0.9));
            AssertInterval(first: last, last, fit.PredictionIntervalAt(last, 0.9));
            AssertInterval(first: 1, last, fit.PredictionIntervalForSum(last, 0.9));

            if (model.Aicc(misses) is { } aicc) Assert.Equal(aicc, fit.Aicc, 1e-9 * misses.Length);
            else Assert.Throws<InvalidOperationException>(() => fit.Aicc);

            void AssertInterval(int first, int last, PredictionInterval interval)
            {
                var (deviation, degreesOfFreedom) = model.ErrorOfSum(misses, first, last);
                var half = new StudentT(degreesOfFreedom).Quantile(0.95) * deviation;
                var sum = Enumerable.Range(first, last - first + 1).Sum(fit.Predict);
                Assert.Equal(sum - half, interval.Lower, share * half + last * room);
                Assert.Equal(sum + half, interval.Upper, share * half + last * room);
            }
        }).CheckOn(40);

    // -log(likelihood) can have several valleys, and Fit goes down only from the low points of a coarse grid. So now
    // and then it misses the lowest one, and a single miss is no fault. A search that got worse misses more often, and
    // that shows in the share over a whole night
    [Fact]
    public void Fit_ComparedWithAllWeights_IsSeldomLessLikely()
    {
        const double usualShare = 0.003; // it was 7 of 3313 on 24 December 2026
        var (fits, missed, worst) = (0, 0, (Excess: 0.0, Series: ""));
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            if (series.HasNoErrors) return;
            var fit = Fit(series);
            var (values, model, _) = Judge(series, fit);

            // both are -2 * a log likelihood, so 0.02 more is 1% less likely
            var best = SmoothingModel.MostLikely(values, series.Period, series.AskForTrend);
            var excess = model.CostOf(values) - best.CostOf(values);

            fits++;
            if (excess > 0.02) missed++;
            if (excess > worst.Excess)
            {
                var call = $"Fit([{string.Join(", ", series.Values())}], {series.Period}, {series.AskForTrend})";
                worst = (excess, call);
            }
        }).CheckOn(25, turns: 3);

        // the count varies by the root of what is expected, and 5 times that is no chance
        var expected = usualShare * fits;
        var result = $"{missed} of {fits} fits are less likely than other weights. The worst: {worst}";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(missed <= expected + 5 * Math.Sqrt(expected) + 1, result);
    }

    [Fact]
    public void Fit_InOtherUnitsAndWithAConstantAdded_GivesTheSameForecast() =>
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            if (series.HasNoErrors) return;

            // left out: with exactly two periods, many weights can be equally likely, and the unit decides between them
            if (series.Period > 1 && series.Steps.Length == 2 * series.Period) return;

            // whole numbers up to 1e9, against the same ones up to 9e10 higher and in units from 1e-6 to 1e6
            var plain = Fit(series with { Unit = 1, Level = 0 });
            var moved = Fit(series);

            var last = 2 * series.Period + 3;
            AssertSame(plain.PredictionIntervalAt(1, 0.9), moved.PredictionIntervalAt(1, 0.9), 1);
            AssertSame(plain.PredictionIntervalForSum(last, 0.9), moved.PredictionIntervalForSum(last, 0.9), last);

            void AssertSame(PredictionInterval expected, PredictionInterval actual, int steps)
            {
                // the search stops where the likelihood is almost flat, and rounding decides where on that
                var room = 0.01 * (expected.Upper - expected.Lower);
                Assert.Equal(expected.Lower, actual.Lower / series.Unit - steps * series.Level, room);
                Assert.Equal(expected.Upper, actual.Upper / series.Unit - steps * series.Level, room);
            }
        }).CheckOn(40);

    // the series are drawn from the model and go on after the fit, so it does not matter how the intervals are worked
    // out. With only three periods, much of the width is for what the fit does not know. It takes the weights that it
    // found as the right ones, so allow 5 points for 50% and half a point for 95%
    [Fact]
    public void PredictionInterval_AfterThreePeriods_HoldsAboutAsOftenAsItSays()
    {
        var held = new SortedDictionary<(string Steps, double Probability), (int Held, int Count)>();
        Property.ForAll(
            Generate.Elements(4, 7), Generate.Between(0, 3), Generate.Between(0, int.MaxValue),
            (period, tenths, seed) =>
            {
                var (level, season) = (tenths / 10.0, 0.3 * (1 - tenths / 10.0));
                var errors = Normal.FromStandardDeviation(0, 1).Sample(new PhiloxRandom(seed), 4 * period);
                double[] values = [.. errors.Select((error, i) => 5 * (i % period) + error + Enumerable.Range(0, i)
                    .Sum(j => errors[j] * (level + ((i - j) % period == 0 ? season : 0))))];

                var fit = ExponentialSmoothing.Fit(values.AsSpan(0, 3 * period), period);

                double[] next = values[(3 * period)..];
                foreach (var probability in new[] { 0.5, 0.95 })
                {
                    Count("next", fit.PredictionIntervalAt(1, probability), next[0]);
                    Count("sum", fit.PredictionIntervalForSum(period, probability), next.Sum());
                }

                void Count(string steps, PredictionInterval interval, double value)
                {
                    var (before, count) = held.GetValueOrDefault((steps, interval.Probability));
                    var holds = value >= interval.Lower && value <= interval.Upper;
                    held[(steps, interval.Probability)] = (holds ? before + 1 : before, count + 1);
                }
            }).CheckOn(60, turns: 3);

        Assert.All(held, entry =>
        {
            var ((steps, probability), (count, all)) = entry;
            var share = count / (double)all;
            TestContext.Current.TestOutputHelper?.WriteLine($"{steps}, {probability}: held {share:P1} of {all}");

            // chance moves the share by its standard error, and 5 of those once in 2 million times
            var room = 0.1 * (1 - probability) + 5 * Math.Sqrt(probability * (1 - probability) / all);
            Assert.InRange(share, probability - room, probability + room);
        });
    }

    private static void CoverHardCases(SeasonalSeries series)
    {
        Property.Cover(Math.Abs(series.Level) >= 1e6, 15, "small beside large");
        Property.Cover(series.Period > 1, 40, "a season");
        Property.Cover(series.Steps.Length < 12, 5, "few values");
        Property.Cover(series.Steps.Length >= 80, 3, "80 values or more");
    }

    private static ExponentialSmoothing Fit(SeasonalSeries series) =>
        series.Period == 1
            ? ExponentialSmoothing.Fit(series.Values(), series.AskForTrend)
            : ExponentialSmoothing.Fit(series.Values(), series.Period, series.AskForTrend);

    /// <summary>The values from the first one on, and the model that the misses and the forecasts belong to.</summary>
    private static (double[] Values, SmoothingModel Model, double Off) Judge(
        SeasonalSeries series, ExponentialSmoothing fit)
    {
        var values = series.Values();
        var first = values[0];
        double[] moved = [.. values.Select(value => value - first)];
        double[] forecasts = [.. Enumerable.Range(1, 2 * series.Period + 3).Select(step => fit.Predict(step) - first)];
        var (model, off) =
            SmoothingModel.Of(moved, fit.Residuals.ToArray(), forecasts, series.Period, series.AskForTrend);

        return (moved, model, off);
    }

    /// <summary>
    /// Level = a, Rise = a * b and Season = (1 - a) * s, where each weight a, b and s is from 0 to 1.
    /// </summary>
    private static void AssertAreWeights(SmoothingModel model, double share)
    {
        Assert.InRange(model.Level, -share, 1 + share);
        Assert.InRange(model.Rise, -share, model.Level + share);
        Assert.InRange(model.Season, -share, 1 - model.Level + share);
    }
}
