using Covary.Numerics.Distributions;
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

            // a double is rounded by a share of 1e-16, so near 1e10 by 1e-6. The level is a sum over all n values, and
            // each step can round again, so allow n times that and 10 times more
            var room = 1e-15 * values.Length * (Math.Abs(series.Values()[0]) + values.Max(Math.Abs));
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
    // that shows in the share over a whole night. A pull request has about 20 fits and lets 2 miss, so it sees only
    // a search that is broken
    [Fact]
    public void Fit_ComparedWithAllWeights_IsSeldomLessLikely()
    {
        const double usualShare = 0.002; // it was 32 of 18,740 on 24 December 2026
        var (fits, missed, worst) = (0, 0, (Excess: 0.0, Series: ""));
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            if (series.HasNoErrors) return;
            var fit = Fit(series);
            var (values, model, _) = Judge(series, fit);

            // both are -2 * a log likelihood, so 0.02 more is 1% less likely
            var best = SmoothingModel.MostLikely(values, series.Period, series.AskForTrend, isRestricted: true);
            var excess = model.CostOf(values, isRestricted: true) - best.CostOf(values, isRestricted: true);

            fits++;
            if (excess > 0.02) missed++;
            if (excess > worst.Excess) worst = (excess, CallOf(series));
        }).CheckOn(25, turns: 3);

        var result = $"{missed} of {fits} fits are less likely than other weights. The worst: {worst}";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(missed <= Rules.MostOf(fits, usualShare), result);
    }

    // Aicc has a search of its own, which can miss the lowest point in the same way. So can the judge, and it does so
    // more often. If Aicc were worked out wrongly, it would be lower than the judge's nearly every time, or higher
    [Fact]
    public void Aicc_ComparedWithAllWeights_IsSeldomHigher()
    {
        const double usualShare = 0.0006, judgesShare = 0.006; // 17 of 29,652 and 130 of 20,524 on 25 December 2026
        var (fits, missed, missedByJudge) = (0, 0, 0);
        var (highest, lowest) = ((Excess: 0.0, Series: ""), (Excess: 0.0, Series: ""));
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            if (series.HasNoErrors) return;
            var fit = Fit(series);
            var first = series.Values()[0];
            double[] values = [.. series.Values().Select(value => value - first)];

            var isEnough = SmoothingModel.HasAicc(values.Length, series.Period, series.AskForTrend);
            Property.Cover(!isEnough, 5, "too few values");
            if (!isEnough)
            {
                Assert.Throws<InvalidOperationException>(() => fit.Aicc());
                return;
            }

            fits++;
            var excess = fit.Aicc() - SmoothingModel.LowestAicc(values, series.Period, series.AskForTrend);
            if (excess > 0.02) missed++;
            if (excess < -0.02) missedByJudge++;
            if (excess > highest.Excess) highest = (excess, CallOf(series));
            if (excess < lowest.Excess) lowest = (excess, CallOf(series));
        }).CheckOn(25, turns: 3);

        var result = $"{missed} of {fits} have a higher Aicc than the judge, and {missedByJudge} a lower one. " +
            $"The furthest: {highest} and {lowest}";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(missed <= Rules.MostOf(fits, usualShare), result);
        Assert.True(missedByJudge <= Rules.MostOf(fits, judgesShare), result);
    }

    // two different answers can be equally likely, and then neither is better. For -1, 0, 2, 5 and 7 a trend weight of
    // 0.986 is less likely than 1 by 5e-8, as in Replay.Parse("6033039004637938801:17"). A few pairs may differ so
    [Fact]
    public void Fit_InOtherUnitsAndWithAConstantAdded_GivesTheSameForecast()
    {
        const double usualShare = 0.00001; // on 25 December 2026 it was 1 of about 200,000
        var (pairs, close) = (0, 0);
        Property.ForAll(SeasonalSeries.Draw, series =>
        {
            CoverHardCases(series);
            if (series.HasNoErrors) return;

            // whole numbers up to 1e9, against the same ones up to 9e10 higher and in units from 1e-6 to 1e6
            var plain = Fit(series with { Unit = 1, Level = 0 });
            var moved = Fit(series);

            // the unit adds the same to every Aicc of these values, so it cannot change which one is lower
            var n = series.Steps.Length;
            if (SmoothingModel.HasAicc(n, series.Period, series.AskForTrend))
                Assert.Equal(plain.Aicc(), moved.Aicc() - 2 * n * Math.Log(series.Unit), 0.02);

            // left out: with exactly two periods, many weights can be equally likely, and the unit decides between them
            if (series.Period > 1 && n == 2 * series.Period) return;

            pairs++;
            var last = 2 * series.Period + 3;
            var differs = Difference(plain.PredictionIntervalAt(1, 0.9), moved.PredictionIntervalAt(1, 0.9), 1)
                ?? Difference(
                    plain.PredictionIntervalForSum(last, 0.9), moved.PredictionIntervalForSum(last, 0.9), last);
            if (differs is null) return;

            // both are judged by the same values. The cost is -2 * the log likelihood
            var (values, one, _) = Judge(series with { Unit = 1, Level = 0 }, plain);
            var (_, other, _) = Judge(series, moved);
            var gap = Math.Abs(one.CostOf(values, isRestricted: true) - other.CostOf(values, isRestricted: true));

            // the search stops where the slope of the cost / n is below 1e-5, which in a flat valley can be up to about
            // 5e-5 * n too high, as for Replay.Parse("508459122457803243:32"). Or there are two valleys, and rounding
            // decides between them. Replay.Parse("5570833226955056486:13") has two that are 0.04 apart. So count both,
            // and fail at once only above 0.5, over 10 times that
            if (gap <= 0.5) close++;
            else Assert.Fail($"{differs}, and -2 * the log likelihood differs by {gap}");

            string? Difference(PredictionInterval expected, PredictionInterval actual, int steps)
            {
                // the search stops where the likelihood is almost flat, and rounding decides where on that
                var room = 1e-3 * (expected.Upper - expected.Lower);
                var added = steps * series.Level;
                var (lower, upper) = (actual.Lower / series.Unit - added, actual.Upper / series.Unit - added);
                var isSame = Math.Abs(expected.Lower - lower) <= room && Math.Abs(expected.Upper - upper) <= room;
                return isSame ? null : $"{expected.Lower} to {expected.Upper} became {lower} to {upper}";
            }
        }).CheckOn(40, maxShrinkAttempts: 100); // each attempt can take 0.2 s

        var result = $"{close} of {pairs} pairs differ but are nearly as likely";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(close <= Rules.MostOf(pairs, usualShare), result);
    }

    // no judge finds the most likely weights of so many values in good time. So this sees a search that ends somewhere
    // else in another unit, and not one that ends at the same poor place in both. ExponentialSmoothingTests has two
    // series for that, with a small trend weight
    [Fact]
    public void Fit_ForYearsOfMonthsOrDays_GivesTheSameForecastInOtherUnits()
    {
        // on 25 December 2026, 5 of 5,840 pairs differed, and 1 of them by more than 0.5 in -2 * the log likelihood
        const double usualShare = 0.0009, usualShareFar = 0.0002;
        var (pairs, different, far, largest) = (0, 0, 0, 0.0);
        Property.ForAll(SeasonalSeries.DrawLong, series =>
        {
            Property.Cover(series.Period == 12, 20, "months");
            Property.Cover(series.Steps.Length >= 700, 20, "700 values or more");

            var plain = Fit(series with { Unit = 1, Level = 0 });
            var moved = Fit(series);
            pairs++;

            var interval = plain.PredictionIntervalAt(1, 0.9);
            var room = 1e-3 * (interval.Upper - interval.Lower);
            var (expected, actual) = (plain.Predict(1), moved.Predict(1) / series.Unit - series.Level);
            if (Math.Abs(expected - actual) <= room) return;

            // the likelihood can have two valleys, and rounding decides between them, as for Replay.Parse("300112:5").
            // Both are judged by the same values, and the cost is -2 * the log likelihood. The one above 0.5 was a real
            // miss: a small ridge near a trend weight of 0.0027 kept one search at 0, and the cost is lowest at 0.0157
            var (values, one, _) = Judge(series with { Unit = 1, Level = 0 }, plain);
            var (_, other, _) = Judge(series, moved);
            var gap = Math.Abs(one.CostOf(values, isRestricted: true) - other.CostOf(values, isRestricted: true));
            different++;
            if (gap > 0.5) far++;
            largest = Math.Max(largest, gap);

            // two valleys have no largest gap, but at 5 one is 12 times as likely as the other, so a search is broken
            if (!(gap <= 5)) Assert.Fail($"{expected} became {actual}, and -2 * the log likelihood differs by {gap}");
        }).CheckOn(8, maxShrinkAttempts: 100); // each attempt fits two long series

        var result = $"{different} of {pairs} pairs differ, {far} of them by more than 0.5 in -2 * the log " +
                     $"likelihood, and the largest gap is {largest:G3}";
        TestContext.Current.TestOutputHelper?.WriteLine(result);
        Assert.True(different <= Rules.MostOf(pairs, usualShare) && far <= Rules.MostOf(pairs, usualShareFar), result);
    }

    private static string CallOf(SeasonalSeries series) =>
        $"Fit([{string.Join(", ", series.Values())}], {series.Period}, {series.AskForTrend})";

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
