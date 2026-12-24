using System.Globalization;
using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class TickGeneratorTests
{
    [Fact]
    public void Between_WhenGivenSimpleRange_MarksRoundValues()
    {
        // 2.6 / 6.5 = 0.4, which rounds up to 0.5. The first multiple of 0.5 past -0.7 is -0.5
        var ticks = TickGenerator.Between(new AxisRange(-0.7, 1.9));

        Assert.Equal([-0.5, 0, 0.5, 1, 1.5], ticks.Select(t => t.Value));
        Assert.Equal(["-0.5", "0.0", "0.5", "1.0", "1.5"], ticks.Select(t => t.Label));
    }

    [Theory]
    [InlineData(6.5, 1)] // 6.5 / 6.5 = 1, which is already round
    [InlineData(6.264, 1)] // the axis under the bars of a die, 1.08 * 5.8
    [InlineData(7, 2)] // 1.08
    [InlineData(15, 5)] // 2.3
    [InlineData(33, 10)] // 5.1
    public void Between_WhenStepIsNotRound_RoundsItUp(double max, double step)
    {
        var ticks = TickGenerator.Between(new AxisRange(0, max));

        Assert.Equal(step, ticks[1].Value - ticks[0].Value);
    }

    [Theory]
    [InlineData(0, 0.6, "0.0", "0.6")] // 0.6 / 0.1 is 5.999999999999999 in doubles
    [InlineData(-0.6, 0, "-0.6", "0.0")]
    [InlineData(-2.7, -1.4, "-2.6", "-1.4")] // 1.3000000000000003 / 6.5 should still round to 0.2
    public void Between_WhenDivisionRounds_StillMarksSevenValues(double min, double max, string first, string last)
    {
        var ticks = TickGenerator.Between(new AxisRange(min, max));

        Assert.Equal(7, ticks.Length);
        Assert.Equal(first, ticks[0].Label);
        Assert.Equal(last, ticks[^1].Label);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(10)]
    [InlineData(1000)]
    public void Between_WhenTheRangeMoves_MarksTheSameStepsInsideIt(int stepsPerUnit)
    {
        var random = new Random(4);
        for (var i = 0; i < 1000; i++)
        {
            // hundredths of a step, so that an end can lie on a mark or a little to either side of it
            var start = 100 * (long)(stepsPerUnit * Math.Pow(10, 8 * random.NextDouble())) * (i % 2 == 0 ? 1 : -1);
            var min = start + random.Next(-1, 2);
            var max = start + 600 + random.Next(-1, 2);

            var perUnit = 100.0 * stepsPerUnit;
            var ticks = TickGenerator.Between(new AxisRange(min / perUnit, max / perUnit));

            var steps = Enumerable.Range(0, 7).Select(step => start + 100 * step);
            Assert.Equal(
                steps.Where(step => step >= min && step <= max),
                ticks.Select(tick => (long)Math.Round(tick.Value * perUnit)));
        }
    }

    [Theory]
    [InlineData(1.7e9, 1.7e9 + 3600)] // an hour of Unix seconds
    [InlineData(1, 1 + 2e-13)] // the narrowest range that is not treated as constant
    [InlineData(1e15, 1e15 + 200)]
    [InlineData(-3e-9, 4e-9)]
    [InlineData(1e-280, 3e-280)]
    [InlineData(-1e300, 1e300)]
    public void Between_WhenRangeIsExtreme_GivesLabelsThatDifferAndMatchTheirValues(double min, double max)
    {
        var ticks = TickGenerator.Between(new AxisRange(min, max));

        Assert.InRange(ticks.Length, 2, 7);
        Assert.Equal(ticks.Length, ticks.Select(t => t.Label).Distinct().Count());

        foreach (var tick in ticks)
        {
            // reading a label back should land on its own tick and not a neighbour
            var labeled = double.Parse(tick.Label, CultureInfo.InvariantCulture);
            Assert.InRange(labeled, tick.Value - 0.01 * (max - min), tick.Value + 0.01 * (max - min));
        }
    }

    [Theory]
    [InlineData(-3e-9, 4e-9, new[] { "-2E-9", "0", "2E-9", "4E-9" })]
    [InlineData(0.95e16, 1.25e16, new[] { "9.50E+15", "1.00E+16" })]
    public void Between_WhenValuesAreVerySmallOrLarge_UsesPowersOfTen(double min, double max, string[] expected)
    {
        var labels = TickGenerator.Between(new AxisRange(min, max)).Select(t => t.Label).ToArray();

        Assert.Equal(expected, labels[..expected.Length]);
    }

    [Theory]
    [InlineData(0, 3, new[] { "1", "10", "100", "1000" })]
    [InlineData(0, 1, new[] { "1", "2", "5", "10" })]
    [InlineData(-2.08, 0.08, new[] { "0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1" })] // 0.01 to 1 with padding
    [InlineData(-6.1, -3.9, new[] { "1E-6", "1E-5", "1E-4" })]
    [InlineData(5.9, 8.1, new[] { "1E+6", "1E+7", "1E+8" })]
    [InlineData(-12, 0, new[] { "1E-12", "1E-10", "1E-8", "1E-6", "1E-4", "1E-2", "1E+0" })] // a step of 2
    [InlineData(-45, 45, new[] { "1E-40", "1E-20", "1E+0", "1E+20", "1E+40" })] // 90 / 6.5 = 13.8, so a step of 20
    public void BetweenLogs_WhenAPowerOfTenOrMoreApart_MarksPowersOfTen(double min, double max, string[] expected) =>
        Assert.Equal(expected, TickGenerator.BetweenLogs(new AxisRange(min, max)).Select(t => t.Label));

    [Fact]
    public void BetweenLogs_WhenUnderAPowerOfTenApart_MarksRoundValues()
    {
        // from 10^0.45 = 2.8 to 10^0.95 = 8.9
        var ticks = TickGenerator.BetweenLogs(new AxisRange(0.45, 0.95));

        Assert.Equal(["3", "4", "5", "6", "7", "8"], ticks.Select(t => t.Label));
    }

    [Fact]
    public void BetweenLogs_WhenRangesAreRandom_GivesTwoToSevenLabelsInsideTheRange()
    {
        var random = new Random(8);
        for (var i = 0; i < 2000; i++)
        {
            var min = 200 * random.NextDouble() - 100;
            var max = min + Math.Pow(10, 4 * random.NextDouble() - 2);

            var ticks = TickGenerator.BetweenLogs(new AxisRange(min, max));

            Assert.InRange(ticks.Length, 2, 7);
            Assert.Equal(ticks.Length, ticks.Select(t => t.Label).Distinct().Count());
            Assert.All(ticks, tick =>
            {
                var labeled = double.Parse(tick.Label, CultureInfo.InvariantCulture);
                Assert.Equal(1, labeled / tick.Value, precision: 9);
                Assert.InRange(Math.Log10(labeled), min - 1e-6, max + 1e-6);
            });
        }
    }
}
