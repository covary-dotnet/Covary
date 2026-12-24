using Covary.Plots.Marks;
using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class PlotBoxPlotTests
{
    [Fact]
    public void BoxPlot_WhenAValueIsFarOut_DrawsTheBoxTheWhiskersAndADot()
    {
        var plot = SquarePlot();
        plot.BoxPlot(["a", "b"], [[5], [0.5, 1, 1.5, 1.5, 2, 3, 3.5, 4, 9]]);

        var figure = new SvgFigure(plot.ToSvg(100, 100));

        // the 9 values of b have their quartiles at the third, fifth and seventh: 1.5, 2 and 3.5
        // the box is 2 high, so a whisker can reach 1.5 * 2 = 3 further, to 6.5. The last value below that is 4
        // each unit is 10 pixels and b stands at x = 1, so its box goes from 7.5 to 12.5 across and 85 to 65 down
        Assert.Equal([7.5, 85, 65, 12.5, 85], figure.Bars[1]);

        // the lines are the whiskers of both boxes, each with its cap, and then the medians
        Assert.Equal([10, 85, 10, 95, 8.75, 95, 11.25, 95], figure.Lines[0][16..24]);
        Assert.Equal([10, 65, 10, 60, 8.75, 60, 11.25, 60], figure.Lines[0][24..]);
        Assert.Equal([7.5, 80, 12.5, 80], figure.Lines[1][4..]);

        var dot = Assert.Single(figure.Shapes("circle"));
        Assert.Equal(("10", "10"), ((string?)dot.Attribute("cx"), (string?)dot.Attribute("cy")));
    }

    // the numbers are from boxplot_stats in Matplotlib 3.11
    [Theory]
    [InlineData(new double[] { 10, 20, 30, 40 }, new[] { 10, 17.5, 25, 32.5, 40 }, new double[0])]
    [InlineData(
        new[] { 31, 4, -9, 2.5, 9, 1, 30, 4.5, 3, 2 },
        new[] { 1, 2.125, 3.5, 7.875, 9 },
        new double[] { -9, 30, 31 })]
    [InlineData(new double[] { 0, 0, 0, 100 }, new double[] { 0, 0, 0, 25, 25 }, new double[] { 100 })]
    [InlineData(new double[] { -100, 0, 0, 0 }, new double[] { -25, -25, 0, 0, 0 }, new double[] { -100 })]
    [InlineData(new double[] { 3, 9 }, new[] { 3, 4.5, 6, 7.5, 9 }, new double[0])]
    [InlineData(new double[] { 7 }, new double[] { 7, 7, 7, 7, 7 }, new double[0])]
    public void BoxPlot_WhenComparedWithMatplotlib_Agrees(double[] values, double[] expected, double[] outliers)
    {
        var box = BoxSummary.Of(values);

        double[] drawn = [box.LowerWhisker, box.LowerQuartile, box.Median, box.UpperQuartile, box.UpperWhisker];
        Assert.Equal(expected, drawn);
        Assert.Equal(outliers, box.Outliers);
    }

    [Fact]
    public void BoxPlot_WhenTheUnitsChange_KeepsTheSameOutliers()
    {
        // the quartiles are 1 and 3, so 6 is exactly 1.5 times the height of the box above it, and is no outlier
        double[] values = [0, 1, 2, 3, 6];

        for (var unit = 0.001; unit < 10; unit += 0.001)
        {
            Assert.Empty(BoxSummary.Of([.. values.Select(value => value * unit)]).Outliers);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(10)]
    [InlineData(1000)]
    public void BoxPlot_WhenValuesAreFractions_HasTheSameOutliersAsInWholeNumbers(int stepsPerUnit)
    {
        var random = new Random(3);
        for (var i = 0; i < 1000; i++)
        {
            // four values and one more for each quarter put the quartiles on values of their own
            var quarter = random.Next(1, 6);
            var start = (long)(stepsPerUnit * Math.Pow(10, 9 * random.NextDouble())) * (i % 2 == 0 ? 1 : -1);
            var steps = Enumerable.Range(0, 4 * quarter + 1).Select(_ => (long)random.Next(16)).Order().ToArray();

            // twice the furthest that a whisker can reach is 5 * upper - 3 * lower, a whole number
            var (lower, upper) = (steps[quarter], steps[3 * quarter]);
            var expected = steps.Where(step => 2 * step < 5 * lower - 3 * upper || 2 * step > 5 * upper - 3 * lower);

            Assert.Equal(expected.Select(ValueAt), BoxSummary.Of([.. steps.Select(ValueAt)]).Outliers);

            double ValueAt(long step) => (start + step) / (double)stepsPerUnit;
        }
    }

    [Theory]
    [InlineData(6, 0)] // the box is from 1 to 3, so a whisker can reach 1.5 * 2 = 3 further
    [InlineData(6.00000001, 1)]
    [InlineData(-2, 0)]
    [InlineData(-2.00000001, 1)]
    public void BoxPlot_WhenAValueIsAboutAsFarAsAWhiskerReaches_IsAnOutlierOnlyBeyondThat(double value, int expected)
    {
        double[] values = value > 0 ? [0, 0, 1, 1, 2, 3, 3, value, 1e10] : [-1e10, value, 1, 1, 2, 3, 3, 4, 4];

        // the value of 1e10 is always one, and it must not make the rule any looser for the others
        Assert.Equal(1 + expected, BoxSummary.Of(values).Outliers.Length);
        Assert.Equal(1 + expected, BoxSummary.Of([.. values.Select(v => 1000 + v)]).Outliers.Length);
    }

    [Fact]
    public void BoxPlot_WhenTheRoundingOfBothQuartilesAddsUp_StillReachesTheFurthestValue()
    {
        // the box is from 0.40 to 0.52 after the point, so a whisker can reach 0.40 - 1.5 * 0.12 = 0.22
        double[] values = [34699490.22, 34699490.38, 34699490.42, 34699490.46, 34699490.5, 34699490.54, 34699490.58];

        Assert.Empty(BoxSummary.Of(values).Outliers);
    }

    [Fact]
    public void BoxPlot_WhenValuesDifferOnlyByRounding_HasNoOutliers()
    {
        // 0.1 + 0.2 is 0.30000000000000004, and the box has no height
        Assert.Empty(BoxSummary.Of([0.3, 0.3, 0.3, 0.3, 0.1 + 0.2]).Outliers);
        Assert.Single(BoxSummary.Of([0.3, 0.3, 0.3, 0.3, 0.3001]).Outliers);
    }

    [Fact]
    public void BoxPlot_WhenTheAxesFitTheData_HaveRoomForEveryValueAndName()
    {
        var plot = new Plot();
        plot.BoxPlot(["Control", "Treated"], [[1, 2, 3, 4, 50], [-60, 1, 2, 3, 4]]);

        var figure = new SvgFigure(plot.ToSvg());

        var (left, top, right, bottom) = figure.Frame;
        Assert.All(figure.Shapes("circle"), dot => Assert.InRange((double)dot.Attribute("cy")!, top + 4, bottom - 4));
        Assert.All(figure.Bars, box => Assert.True(left < box[0] && box[3] < right));

        // a name is under the middle of its box
        var middles = figure.Bars.Select(box => (box[0] + box[3]) / 2);
        Assert.Equal(middles.First(), (double)figure.Text("Control").Attribute("x")!, tolerance: 0.01);
        Assert.Equal(middles.Last(), (double)figure.Text("Treated").Attribute("x")!, tolerance: 0.01);
    }

    [Fact]
    public void BoxPlot_WhenThereAreNoOutliers_HasRoomForBothWhiskers()
    {
        var plot = new Plot();
        plot.BoxPlot(["All"], [[1, 4, 5, 6, 9]]);

        // the numbers of a line are x and y in turn, and the whiskers are the first line
        var figure = new SvgFigure(plot.ToSvg());
        var heights = figure.Lines[0].Where((_, i) => i % 2 == 1);
        Assert.All(heights, y => Assert.InRange(y, figure.Frame.Top + 1, figure.Frame.Bottom - 1));
    }

    [Fact]
    public void BoxPlot_WhenThereIsOneGroup_LeavesSpaceBesideTheBox()
    {
        var plot = new Plot();
        plot.BoxPlot(["All"], [[1, 2, 3]]);

        var figure = new SvgFigure(plot.ToSvg());

        var box = Assert.Single(figure.Bars);
        Assert.InRange(box[3] - box[0], 0, (figure.Frame.Right - figure.Frame.Left) / 2);
    }

    [Fact]
    public void BoxPlot_WhenLabelled_HasABlockInTheLegendInItsColor()
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1]);
        plot.BoxPlot(["a"], [[1, 2, 3, 100]], label: "Measured");

        var figure = new SvgFigure(plot.ToSvg());

        Assert.NotNull(figure.Text("Measured"));
        var blocks = figure.Shapes("path").Where(path => path.Attribute("fill-opacity") is not null).ToArray();
        Assert.Equal(2, blocks.Length);
        Assert.All(
            blocks.Concat(figure.Shapes("circle")),
            shape => Assert.Equal($"{PlotColor.Rust}", (string?)shape.Attribute("fill")));
        Assert.Contains(figure.Shapes("path"), path => (string?)path.Attribute("stroke") == $"{PlotColor.Rust}");
    }

    [Fact]
    public void BoxPlot_WhenYIsLogarithmic_PlacesTheQuartilesOfTheValues()
    {
        var plot = new Plot { Axes = false, LogY = true, XLimits = (-1, 1), YLimits = (1, 100) };
        plot.BoxPlot(["a"], [[1, 10, 100]]);

        // the quartiles are 5.5 and 55, a power of ten apart, so the box is half of the 100 pixels high
        // log10(5.5) = 0.74036, so its bottom is 37.02 up
        var box = Assert.Single(new SvgFigure(plot.ToSvg(100, 100)).Bars);
        Assert.Equal([62.98, 12.98], box[1..3]);
    }

    [Fact]
    public void BoxPlot_WhenItCannotBeDrawn_ThrowsNamingThePositionAndLeavesPlotUnchanged()
    {
        var plot = new Plot();

        AssertRejects("At least one group is required", () => plot.BoxPlot([], []));
        AssertRejects("Expected 2 groups, but got 1", () => plot.BoxPlot(["a", "b"], [[1]]));
        AssertRejects(
            "At least one point is required (Parameter 'groups[1]')",
            () => plot.BoxPlot(["a", "b"], [[1], []]));
        AssertRejects("groups[1][2] is NaN", () => plot.BoxPlot(["a", "b"], [[1], [1, 2, double.NaN]]));
        AssertRejects("groups[0][0] is 0, but must be above 0", () => new Plot { LogY = true }.BoxPlot(["a"], [[0]]));
        Assert.Throws<InvalidOperationException>(() => new Plot { LogX = true }.BoxPlot(["a"], [[1]]));
        Assert.Empty(plot.Marks);

        plot.Bars(["a", "b"], [1, 2]);
        AssertRejects("The plot already has other names along x", () => plot.BoxPlot(["b", "a"], [[1], [2]]));
        Assert.Single(plot.Marks);
    }
}
