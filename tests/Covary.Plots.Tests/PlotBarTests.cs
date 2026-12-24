namespace Covary.Plots.Tests;

public class PlotBarTests
{
    [Fact]
    public void Bars_WhenGivenTwoHeights_DrawsSeparateBarsUpFromZero()
    {
        var plot = new Plot();
        plot.Bars([0, 100], [50, 100]);

        var bars = new SvgFigure(plot.ToSvg(width: 270, height: 194)).Bars;

        // each bar is 0.8 * 100 = 80 wide, so they cover -40 to 140, and 4% padding makes that -47.2 to 147.2
        // the label "100" is 3 * 0.6 * 12 = 21.6 wide, so the data starts at 26 + 21.6 + 8 = 55.6
        // that leaves 270 - 55.6 - 20 = 194.4 pixels, or one for each unit
        // x pixels are then 55.6 + 47.2 + x. The y axis runs from 0 to 104 in 104 pixels, so y pixels are 144 - y
        Assert.Equal([62.8, 144, 94, 142.8, 144], bars[0]);
        Assert.Equal([162.8, 144, 44, 242.8, 144], bars[1]);
    }

    [Fact]
    public void Bars_WhenHeightIsNegative_HangsItBelowZero()
    {
        var plot = new Plot();
        plot.Bars([1, 2], [1, -1]);

        var bars = new SvgFigure(plot.ToSvg()).Bars;

        // the data is 360 pixels tall from 40 to 400, for the range -1.08 to 1.08, so 0 is at 220 and 1 is 166.67 away
        Assert.Equal([220, 53.33], bars[0][1..3]);
        Assert.Equal([220, 386.67], bars[1][1..3]);
    }

    [Fact]
    public void Bars_WhenEveryHeightIsZero_StillHasAnAxisFromZero()
    {
        var plot = new Plot();
        plot.Bars([1, 2], [0, 0]);

        Assert.All(new SvgFigure(plot.ToSvg()).Bars, bar => Assert.Equal([400, 400], bar[1..3]));
    }

    [Theory]
    [InlineData(new double[] { 0, 10, 12, 30 }, 1.6)] // 0.8 of the gap from 10 to 12
    [InlineData(new double[] { 5 }, 0.8)] // no gap to measure, so 0.8 of 1
    public void Bars_WhenAdded_FitsTheSmallestGap(double[] x, double expected)
    {
        var plot = new Plot();
        plot.Bars(x, x);

        Assert.Equal(expected, plot.Series[0].BarWidth);
    }

    [Fact]
    public void Bars_WhenXIsVerySpreadOut_KeepsEveryBarAPixelWide()
    {
        var plot = new Plot();
        plot.Bars([0, 1, 1e6], [1, 2, 3]);

        Assert.All(new SvgFigure(plot.ToSvg()).Bars, bar => Assert.Equal(1, bar[3] - bar[0], precision: 6));
    }

    [Fact]
    public void Bars_WhenHeightIsNaN_SkipsThatBar()
    {
        var gap = new Plot();
        gap.Bars([1, 2, 3], [4, 5, double.NaN]);
        var expected = new Plot();
        expected.Bars([1, 2], [4, 5]);

        Assert.Equal(expected.ToSvg(), gap.ToSvg());
    }

    [Theory]
    [InlineData(0, 1, "x[1]")] // the same x twice
    [InlineData(-1, 1, "x[1]")]
    [InlineData(1, double.PositiveInfinity, "heights[1]")]
    public void Bars_WhenValueCannotBeDrawn_ThrowsNamingThePosition(double x, double height, string position)
    {
        var exception = Assert.Throws<ArgumentException>(() => new Plot().Bars([0, x], [1, height]));

        Assert.StartsWith(position, exception.Message);
    }

    [Fact]
    public void Bars_WhenGivenNames_WritesEachNameUnderItsBar()
    {
        var plot = new Plot();
        plot.Bars(["tails", "heads"], [0.4, 0.6]);

        var figure = new SvgFigure(plot.ToSvg());

        // only the names are centred on a tick, because they take the place of the numbers
        var names = figure.TextPositions(anchor: "middle");
        Assert.Equal(["tails", "heads"], figure.Shapes("text").Take(2).Select(text => text.Value));
        Assert.Equal(2, names.Length);

        // the middle of a bar is halfway from its left to its right
        Assert.All(figure.Bars.Zip(names), pair =>
            Assert.Equal((pair.First[0] + pair.First[3]) / 2, pair.Second, tolerance: 0.01));
    }

    [Fact]
    public void Bars_WhenThereIsOnlyOneName_StillDrawsIt()
    {
        var plot = new Plot();
        plot.Bars(["certain"], [1]);

        Assert.NotNull(new SvgFigure(plot.ToSvg()).Text("certain"));
    }

    [Theory]
    [InlineData(0.5, 1.5, new[] { "heads" })]
    [InlineData(5, 6, new string[0])]
    public void Bars_WhenLimitsLeaveSomeOut_LeavesOutTheirNames(double min, double max, string[] expected)
    {
        var plot = new Plot { XLimits = (min, max) };
        plot.Bars(["tails", "heads"], [0.4, 0.6]);

        var texts = new SvgFigure(plot.ToSvg()).Shapes("text");

        Assert.Equal(expected, texts.Where(t => (string?)t.Attribute("text-anchor") == "middle").Select(t => t.Value));
    }

    [Fact]
    public void Bars_WhenNamesAreAlreadyDifferent_ThrowsAndLeavesPlotUnchanged()
    {
        var plot = new Plot();
        plot.Bars(["tails", "heads"], [0.4, 0.6]);

        Assert.Throws<ArgumentException>("names", () => plot.Bars(["heads", "tails"], [0.6, 0.4]));
        Assert.Throws<ArgumentException>("heights", () => plot.Bars(["tails", "heads"], [1]));

        Assert.Single(plot.Series);
    }

    [Fact]
    public void Histogram_WhenValuesAreOnEdges_CountsThemInTheBinOnTheRight()
    {
        var plot = new Plot();
        plot.Histogram([3, 0, 1, 4, 1, 2.5], bins: 4);

        // the edges are 0, 1, 2, 3 and 4. Both 1s are in the bin from 1 to 2, and the largest value joins the 3
        var series = Assert.Single(plot.Series);
        Assert.Equal([0.5, 1.5, 2.5, 3.5], series.X);
        Assert.Equal([1, 2, 1, 2], series.Upper);
    }

    [Fact]
    public void Histogram_WhenDivisionRounds_StillFindsTheRightEdge()
    {
        var plot = new Plot();
        plot.Histogram([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1], bins: 10);

        Assert.Equal([1, 1, 1, 1, 1, 1, 1, 1, 1, 2], plot.Series[0].Upper);
    }

    [Fact]
    public void Histogram_WhenRoundingErrorsAddUp_StillFindsTheRightEdge()
    {
        // this comes to 99.9999999999986
        var hundred = 0.0;
        for (var i = 0; i < 1000; i++) hundred += 0.1;

        var plot = new Plot();
        plot.Histogram([0, hundred, 200], bins: 2);

        Assert.Equal([1, 2], plot.Series[0].Upper);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(10)]
    [InlineData(1000)]
    public void Histogram_WhenValuesAreFractions_AgreesWithCountingInWholeNumbers(int stepsPerUnit)
    {
        // from about 1 to 1,000,000,000, on both sides of zero
        var random = new Random(1);
        for (var i = 0; i < 300; i++)
        {
            var start = (long)(stepsPerUnit * Math.Pow(10, 9 * random.NextDouble())) * (i % 2 == 0 ? 1 : -1);
            AssertCountsLikeWholeNumbers(new Plot(), random, step => (start + step) / (double)stepsPerUnit);
        }
    }

    [Theory]
    [InlineData(100)]
    [InlineData(1000)]
    [InlineData(60_000)]
    [InlineData(86_400_000)]
    public void Histogram_WhenValuesAreDates_AgreesWithCountingInWholeNumbers(int milliseconds)
    {
        var random = new Random(2);
        for (var i = 0; i < 300; i++)
        {
            var start = new DateTime(random.Next(1, 9900), 3, 1).AddMilliseconds(random.Next(86_400_000));
            AssertCountsLikeWholeNumbers(
                new Plot { DateX = true },
                random,
                step => Plot.ToX(start.AddMilliseconds((double)step * milliseconds)));
        }
    }

    [Fact]
    public void Histogram_WhenBinsAreATenthOfAMillisecond_KeepsDatesBetweenTheirEdges()
    {
        // one value in the middle of each bin, and one at each end
        var start = new DateTime(2026, 3, 1, 9, 0, 0);
        var middles = Enumerable.Range(0, 100).Select(i => start.AddMicroseconds(100 * i + 50));

        var plot = new Plot { DateX = true };
        plot.Histogram([.. middles.Prepend(start).Append(start.AddMilliseconds(10)).Select(Plot.ToX)], bins: 100);

        Assert.Equal([2, .. Enumerable.Repeat(1.0, 98), 2], plot.Series[0].Upper);
    }

    [Theory]
    [InlineData(1 - 1e-10, 2, 1)] // within a billionth of the edge, so it is on it
    [InlineData(1 - 1e-8, 2, 2)]
    [InlineData(1 - 1e-8, 1000, 2)]
    public void Histogram_WhenAValueIsCloseToAnEdge_AllowsABillionthOfABin(double value, int bins, double expected)
    {
        // each bin is 1 wide
        var plot = new Plot();
        plot.Histogram([0, value, bins], bins);

        Assert.Equal(expected, plot.Series[0].Upper[0]);
    }

    [Fact]
    public void Histogram_WhenAValueIsJustBeforeAnEdge_CountsItInTheBinOnTheLeft()
    {
        var plot = new Plot();
        plot.Histogram([0, 0.9995, 2], bins: 2);

        Assert.Equal([2, 1], plot.Series[0].Upper);
    }

    [Fact]
    public void Histogram_WhenDensity_GivesTheBarsATotalAreaOfOne()
    {
        var plot = new Plot();
        plot.Histogram([0, 1, 1, 4], bins: 2, density: true);

        // each bin is 2 wide. Three of the four values are in the first, so its height is 3 / (4 * 2) = 0.375
        // the other has a height of 1 / (4 * 2) = 0.125
        // the areas are 2 * 0.375 = 0.75 and 2 * 0.125 = 0.25
        Assert.Equal([0.375, 0.125], plot.Series[0].Upper);
    }

    [Theory]
    [InlineData(8, 4)] // 2 * 8^(1/3) = 2 * 2
    [InlineData(100, 9)] // 2 * 4.64 = 9.28
    [InlineData(1000, 20)]
    public void Histogram_WhenBinsAreOmitted_UsesMoreForMoreValues(int count, int expected)
    {
        var plot = new Plot();
        plot.Histogram([.. Enumerable.Range(0, count)]);

        Assert.Equal(expected, plot.Series[0].X.Length);
    }

    [Theory]
    [InlineData(new double[] { 7 })]
    [InlineData(new double[] { 7, 7, 7 })]
    public void Histogram_WhenValuesAreEqual_DrawsOneBarAroundThem(double[] values)
    {
        var plot = new Plot();
        plot.Histogram(values);

        // 10% of 7 on each side
        var series = Assert.Single(plot.Series);
        Assert.Equal(7, Assert.Single(series.X), precision: 12);
        Assert.Equal(1.4, series.BarWidth, precision: 12);
        Assert.Equal(values.Length, Assert.Single(series.Upper));
    }

    [Fact]
    public void Histogram_WhenValuesAreEqualAndBinsAreGiven_KeepsThatManyBins()
    {
        var plot = new Plot();
        plot.Histogram([10, 10, 10, 10], bins: 5, density: true);

        // 10% of 10 on each side is 9 to 11, so each bin is 0.4 wide, and the middle one has a height of 1 / 0.4
        var series = Assert.Single(plot.Series);
        Assert.Equal([9.2, 9.6, 10, 10.4, 10.8], series.X.Select(x => Math.Round(x, 12)));
        Assert.Equal([0, 0, 2.5, 0, 0], series.Upper.Select(height => Math.Round(height, 12)));
    }

    [Theory]
    [InlineData(3, 1)]
    [InlineData(110, 1)] // 6.1 pixels wide
    [InlineData(113, 0)] // 5.9 pixels wide
    public void Histogram_WhenBinsHaveEqualHeights_LeavesAPixelBetweenBarsWithRoomForIt(int bins, double expected)
    {
        var plot = new Plot();
        plot.Histogram([.. Enumerable.Range(0, bins)], bins);

        var bars = new SvgFigure(plot.ToSvg()).Bars;

        Assert.Equal(bins, bars.Length);

        // coordinates are rounded to 0.01, so allow one step of that
        Assert.All(
            bars.Zip(bars.Skip(1)),
            pair => Assert.Equal(expected, pair.Second[0] - pair.First[3], tolerance: 0.011));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Histogram_WhenValueHasNoBin_ThrowsNamingThePosition(double value)
    {
        var exception = Assert.Throws<ArgumentException>(() => new Plot().Histogram([0, value]));

        Assert.StartsWith("values[1]", exception.Message);
    }

    [Fact]
    public void Histogram_WhenNothingCanBeCounted_ThrowsNamingTheArgument()
    {
        Assert.Throws<ArgumentException>("values", () => new Plot().Histogram([]));
        Assert.Throws<ArgumentOutOfRangeException>("bins", () => new Plot().Histogram([1, 2], bins: 0));
    }

    /// <summary>Draws values that are whole steps apart, and checks the bins by counting those steps.</summary>
    private static void AssertCountsLikeWholeNumbers(Plot plot, Random random, Func<long, double> valueAt)
    {
        var (bins, stepsPerBin) = (random.Next(1, 40), random.Next(1, 5));
        var last = bins * stepsPerBin;
        int[] steps = [0, last, .. Enumerable.Range(0, 30).Select(_ => random.Next(last + 1))];

        var expected = new double[bins];
        foreach (var step in steps) expected[Math.Min(step / stepsPerBin, bins - 1)]++;

        plot.Histogram([.. steps.Select(step => valueAt(step))], bins);
        Assert.Equal(expected, plot.Series[0].Upper);
    }
}
