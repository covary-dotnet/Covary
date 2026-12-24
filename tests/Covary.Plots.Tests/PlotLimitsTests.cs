using System.Globalization;
using Covary.Plots.Layout;

namespace Covary.Plots.Tests;

/// <summary>Values of any size, one value or equal ones, and both sides of each limit of a plot.</summary>
public class PlotLimitsTests
{
    private static readonly double[] Sizes =
        [0, 1e-300, 1e-279, 1e-6, 1, 123.456, 1e6, 739_000, 1e15, 1e17, 1e100, 1e299, -1e-6, -1, -1e17, -1e299];

    [Fact]
    public void ToSvg_ForOneValueOrEqualOnesOfAnySize_DrawsThemInsideTheFrame()
    {
        foreach (var size in Sizes)
        {
            Action<Plot>[] marks =
            [
                plot => plot.Scatter([size], [size]),
                plot => plot.Scatter([1, 2, 3], [size, size, size]),
                plot => plot.Scatter([size, size * (1 + 1e-15)], [0, 1]),
                plot => plot.Scatter([0, size], [size, 0])
            ];

            foreach (var mark in marks)
                foreach (var axes in new[] { true, false })
                {
                    var plot = new Plot { Axes = axes };
                    mark(plot);

                    var svg = plot.ToSvg();
                    var figure = new SvgFigure(svg);
                    var (left, top, right, bottom) = figure.Frame;

                    Assert.DoesNotContain("NaN", svg);
                    Assert.DoesNotContain("\u221E", svg); // how .NET writes infinity
                    Assert.All(figure.Shapes("circle"), dot =>
                    {
                        Assert.InRange((double)dot.Attribute("cx")!, left, right);
                        Assert.InRange((double)dot.Attribute("cy")!, top, bottom);
                    });
                }
        }
    }

    [Fact]
    public void ToSvg_ForRangesOfAnySizeAndWidth_PutsEachLabelAtItsValue()
    {
        // two dots at known values give the scale, and then every label can be read back and measured
        foreach (var start in Sizes.Where(size => size is 0 || Math.Abs(size) is > 1e-7 and < 1e18))
            foreach (var share in new[] { 1e-12, 1e-6, 0.01, 1, 1000 })
            {
                var end = start + share * (start == 0 ? 1 : Math.Abs(start));
                var plot = new Plot();
                plot.Scatter([start, end], [0, 1]);

                var figure = new SvgFigure(plot.ToSvg());
                var dots = figure.Shapes("circle").Select(dot => (double)dot.Attribute("cx")!).ToArray();
                var labels = figure.Shapes("text")
                    .Where(text => (string?)text.Attribute("text-anchor") == "middle")
                    .ToArray();

                Assert.InRange(labels.Length, 2, 7);
                Assert.All(labels, label =>
                {
                    var value = double.Parse(label.Value, CultureInfo.InvariantCulture);
                    var place = dots[0] + (value - start) / (end - start) * (dots[1] - dots[0]);
                    Assert.Equal(place, (double)label.Attribute("x")!, 0.6); // in pixels, of 700
                });
            }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Covering_WhenValuesAlmostAgree_NeedsMoreThanATenthOfATrillionth(double unit)
    {
        // 1e-13 of the size can be rounding. Apart, they keep their own range, and equal ones get 10% on each side
        var apart = AxisRange.Covering([unit, unit * (1 + 2e-13)]);
        var equal = AxisRange.Covering([unit, unit * (1 + 0.5e-13)]);

        Assert.InRange(apart.Width / unit, 2e-13, 2.5e-13);
        Assert.Equal(0.2, equal.Width / unit, 1e-9);
    }

    [Fact]
    public void Line_AtTheLargestValue_DrawsItAndRefusesMore()
    {
        foreach (var sign in new[] { 1, -1 })
        {
            var plot = new Plot();
            plot.Line([0, 1], [0, sign * 1e300]);
            Assert.DoesNotContain("NaN", plot.ToSvg());

            PlotHelpers.AssertRejects($"y[1] is {sign * 1.1e300}", () => plot.Line([0, 1], [0, sign * 1.1e300]));
        }

        // below 1e-280 a value counts as 0
        Assert.Equal(1e-279, AxisRange.Covering([1e-279]).Max, 1.1e-280);
        Assert.Equal(1, AxisRange.Covering([1e-281]).Max);
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(1e12)]
    [InlineData(1e300)]
    [InlineData(-1e300)]
    public void ToSvg_WhenValuesAreFarOutsideTheAxes_StaysWhereChromeStillDraws(double value)
    {
        var plot = new Plot { XLimits = (0, 1), YLimits = (0, 1) };
        plot.Scatter([0.5, value], [value, 0.5]);
        plot.Bars([0.5], [value]);
        plot.Line([0, 1], [0, value]);

        // no number has 11 digits before the point, so none reaches 1e10 pixels
        Assert.DoesNotMatch(@"(?<![\d.])\d{11}", plot.ToSvg());
    }

    [Theory]
    [InlineData(1e-6, 0)]
    [InlineData(1, 0)]
    [InlineData(1e6, 0)]
    [InlineData(1, 1000)]
    [InlineData(1, -1e6)]
    public void CountInBins_WhenAValueIsJustBelowAnEdge_TakesABillionthOfABinForRounding(double unit, double start)
    {
        // ten bins of one unit. The value is just below the edge between the third and the fourth
        double[] Count(double below) =>
            BarLayout.CountInBins([(start + 3 - below) * unit], new AxisRange(start * unit, (start + 10) * unit), 10);

        Assert.Equal(1, Count(5e-10)[3]);
        Assert.Equal(1, Count(5e-9)[2]);
    }

    [Fact]
    public void CountInBins_WhenBinsAreMinutesOfADate_TellsAMillisecondFromAnEdge()
    {
        // days since the year 1, where doubles are 1e-10 apart, which is 10 microseconds
        const double day = 739_000;
        double[] Count(double milliseconds) => BarLayout.CountInBins(
            [day + 3 / 1440.0 - milliseconds / 86_400_000], new AxisRange(day, day + 10 / 1440.0), 10);

        Assert.Equal(1, Count(0)[3]);
        Assert.Equal(1, Count(1)[2]);
    }

    [Fact]
    public void Histogram_ForWholeNumbersInAnyUnit_CountsLikeWholeNumbers()
    {
        // value k goes in bin k / width, and the largest in the last bin. With 0.1 as the unit, most edges round
        foreach (var width in new[] { 1, 2, 5, 10 })
            foreach (var unit in new[] { 0.1, 0.7, 1e-6, 1, 1e6 })
                foreach (var start in new[] { 0, -3, 1000, 739_000 })
                    foreach (var bins in new[] { 1, 10, 60 })
                    {
                        int[] whole = [.. Enumerable.Range(0, bins * width + 1)];
                        double[] values = [.. whole.Select(k => (start + k) * unit)];

                        var counts = BarLayout.CountInBins(values, new AxisRange(values[0], values[^1]), bins);

                        var expected = new double[bins];
                        foreach (var k in whole) expected[Math.Min(k / width, bins - 1)]++;
                        Assert.Equal(expected, counts);
                    }
    }

    [Theory]
    [InlineData(0.00011, "0.00010")]
    [InlineData(0.00009, "8E-5")]
    [InlineData(9e14, "800000000000000")]
    [InlineData(1.1e15, "1.0E+15")]
    public void Between_WhenValuesAreSmallOrLarge_ChangesToPowersOfTen(double max, string last) =>
        Assert.Equal(last, TickGenerator.Between(new AxisRange(0, max))[^1].Label);
}
