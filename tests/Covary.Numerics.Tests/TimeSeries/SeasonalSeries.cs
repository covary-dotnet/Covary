using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>
/// A level, a trend, a season with one value for each month of a period, a jump, and what happens at each step. Apart
/// from the unit all of it is whole numbers, and any of it is often 0. AskForTrend says which model to fit, whatever
/// the values do.
/// </summary>
internal sealed record SeasonalSeries(
    double Unit, double Level, double Trend, int[] Season, int Jump, int JumpAt, bool AskForTrend,
    SeasonalSeries.Step[] Steps)
{
    /// <summary>
    /// Drift moves the level for good, Bend the trend, and Turn this month of the season. Noise is gone after a step.
    /// </summary>
    public sealed record Step(int Drift, int Bend, int Turn, int Noise);

    /// <summary>1 for a series without a season.</summary>
    public int Period => Season.Length;

    /// <summary>From the fewest values that a fit takes, up to 200.</summary>
    public static Generator<SeasonalSeries> Draw { get; } =
        from unit in HardNumbers.Unit
        from level in HardNumbers.Offset
        from trend in Generate.Frequency(
            (2, Generate.Constant(0.0)),
            (2, Generate.Between(-5, 5).Select(rise => (double)rise)),
            (1, HardNumbers.Positive(1, 7))) // beside a steep line, the rest is tiny
        from period in Generate.Elements(1, 1, 1, 2, 4, 4, 7, 12)
        from season in Generate.Between(-9, 9).Array(period, period)
        from jump in OftenZero(50)
        from jumpAt in Generate.Between(1, 30)
        from drift in Generate.Elements(0, 0, 1, 5)
        from bend in Generate.Elements(0, 0, 0, 1)
        from turn in Generate.Elements(0, 0, 0, 3)
        from noise in Generate.Elements(0, 1, 9, 9)
        from askForTrend in Generate.Boolean()
        let fewest = Math.Max(2 * period, askForTrend && period > 1 ? period + 5 : 5)
        from length in Generate.Frequency(
            (3, Generate.Between(fewest, fewest + 3)),
            (3, Generate.Between(fewest, fewest + 12)),
            (2, Generate.Between(fewest, fewest + 40)),
            (1, Generate.Between(80, 200)))
        from steps in Generate.Build(
            Generate.Between(-drift, drift), Generate.Between(-bend, bend), Generate.Between(-turn, turn),
            Generate.Between(-noise, noise), (d, b, t, e) => new Step(d, b, t, e)).Array(length, length)
        select new SeasonalSeries(unit, level, trend, period == 1 ? [0] : season, jump, jumpAt, askForTrend, steps);

    /// <summary>Years of months or days, 400 values or more: a line, a season, a jump and a drifting level.</summary>
    public static Generator<SeasonalSeries> DrawLong { get; } =
        from unit in HardNumbers.Unit
        from level in HardNumbers.Offset
        from trend in Generate.Between(-5, 5)
        from period in Generate.Elements(7, 12)
        from season in Generate.Between(-9, 9).Array(period, period)
        from jump in OftenZero(50)
        from jumpAt in Generate.Between(1, 30)
        from drift in Generate.Between(0, 5)
        from noise in Generate.Between(1, 9)
        from length in Generate.Between(400, 1000)
        from steps in Generate.Build(
            Generate.Between(-drift, drift), Generate.Between(-noise, noise),
            (d, e) => new Step(d, Bend: 0, Turn: 0, e)).Array(length, length)
        select new SeasonalSeries(unit, level, trend, season, jump, jumpAt, AskForTrend: true, steps);

    public double[] Values() =>
        [.. Changes().Select((change, i) => Unit * (Level + Trend * i + Season[i % Period] + change))];

    /// <summary>
    /// Whether a season, and a line if there is a trend, go through all values, so that there is nothing to learn from.
    /// </summary>
    public bool HasNoErrors
    {
        get
        {
            // of whole numbers the errors are 0 apart from rounding, or far above it
            var whole = (this with { Unit = 1, Level = 0 }).Values();
            return SmoothingModel.WithoutLineAndSeason(whole, Period, AskForTrend).Max(Math.Abs) < 1e-3;
        }
    }

    /// <summary>What a line and a season that stay the same leave out.</summary>
    private double[] Changes()
    {
        var (level, trend, season) = (0, 0, new int[Period]);
        return [.. Steps.Select((step, i) =>
        {
            trend += step.Bend;
            level += trend + step.Drift + (i == JumpAt ? Jump : 0);
            season[i % Period] += step.Turn;
            return (double)(level + season[i % Period] + step.Noise);
        })];
    }

    private static Generator<int> OftenZero(int most) =>
        Generate.Frequency((2, Generate.Constant(0)), (1, Generate.Between(-most, most)));
}
