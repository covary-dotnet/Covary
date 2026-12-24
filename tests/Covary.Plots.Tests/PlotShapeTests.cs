using System.Globalization;
using System.Xml.Linq;
using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class PlotShapeTests
{
    [Fact]
    public void Segment_WhenGivenTwoPoints_JoinsThemWithYPointingUp()
    {
        var plot = SquarePlot();
        plot.Segment((1, 2), (3, 8));

        // (1, 2) is 10 pixels across and 20 up from the bottom, which is 80 down from the top
        Assert.Equal([10, 80, 30, 20], Assert.Single(Draw(plot).Lines));
    }

    [Fact]
    public void Segment_WhenGivenAWidth_IsAsWideInPixels()
    {
        var plot = SquarePlot();
        plot.Segment((1, 2), (3, 8), width: 5);

        Assert.Equal("5", (string?)Assert.Single(Draw(plot).Shapes("path")).Attribute("stroke-width"));
    }

    [Fact]
    public void Arrow_WhenDrawn_EndsItsHeadExactlyOnTheSecondPoint()
    {
        var plot = SquarePlot();
        plot.Arrow((1, 1), (7, 9));

        var figure = Draw(plot);

        // the point (7, 9) is 70 pixels across and 10 down
        var head = Corners(Assert.Single(figure.Shapes("polygon")));
        Assert.Equal((70, 10), head[0]);

        // the other two corners are equally far from the tip, so the head does not lean to one side
        Assert.Equal(DistanceToTip(head[1]), DistanceToTip(head[2]), tolerance: 0.01);

        // the line stops halfway between them, where the head begins
        var line = Assert.Single(figure.Lines);
        Assert.Equal([10, 90], line[..2]);
        Assert.Equal((head[1].X + head[2].X) / 2, line[2], tolerance: 0.01);
        Assert.Equal((head[1].Y + head[2].Y) / 2, line[3], tolerance: 0.01);

        double DistanceToTip((double X, double Y) corner) => double.Hypot(corner.X - head[0].X, corner.Y - head[0].Y);
    }

    [Fact]
    public void Arrow_WhenShorterThanItsHead_ShrinksTheHeadAndHasNoLine()
    {
        var plot = SquarePlot();
        plot.Arrow((5, 5), (5.5, 5));

        var figure = Draw(plot);

        // the whole arrow is 5 pixels long, so the head reaches from its tip at 55 back to 50
        var head = Corners(Assert.Single(figure.Shapes("polygon")));
        Assert.Equal([55, 50, 50], head.Select(corner => corner.X));
        Assert.Empty(figure.Lines);
    }

    [Fact]
    public void Arrow_WhenItHasNoLength_DrawsNothing()
    {
        var plot = SquarePlot();
        plot.Arrow((5, 5), (5, 5));

        var figure = Draw(plot);

        Assert.Empty(figure.Lines);
        Assert.Empty(figure.Shapes("polygon"));
    }

    [Fact]
    public void Arrow_WhenOnlyRoundingSeparatesItsEnds_IsNotDrawn()
    {
        // 0.1 + 0.2 is 0.30000000000000004, so this arrow is 5e-17 long
        var plot = new Plot { Axes = false };
        plot.Arrow((0.3, 1), (0.1 + 0.2, 1));

        var svg = plot.ToSvg();

        Assert.DoesNotContain("NaN", svg);
        Assert.DoesNotContain("<polygon", svg);
        Assert.Contains("height=\"450\"", svg);
    }

    [Fact]
    public void Rectangle_WhenHeightIsNegative_HangsDownFromItsCorner()
    {
        var plot = SquarePlot();
        plot.Rectangle((2, 6), width: 3, height: 2);
        plot.Rectangle((2, 6), width: 3, height: -2);

        var rectangles = Draw(plot).Shapes("polygon").Select(Corners).ToArray();

        // y = 6 is 40 down from the top, 8 is 20 down and 4 is 60 down
        Assert.Equal([(20, 40), (50, 40), (50, 20), (20, 20)], rectangles[0]);
        Assert.Equal([(20, 40), (50, 40), (50, 60), (20, 60)], rectangles[1]);
    }

    [Fact]
    public void Circle_WhenThereAreNoAxes_IsRound()
    {
        var plot = SquarePlot();
        plot.Circle((4, 7), radius: 2);

        Assert.Equal((40, 30, 20, 20), Ellipse(Draw(plot)));
    }

    [Fact]
    public void Circle_WhenTheAxesHaveDifferentScales_StretchesWithThem()
    {
        var plot = new Plot { XLimits = (0, 10), YLimits = (0, 100) };
        plot.Circle((5, 50), radius: 5);

        var figure = new SvgFigure(plot.ToSvg());

        // it reaches both ends of the x axis, but only from 45 to 55 up the y axis
        var (left, top, right, bottom) = figure.Frame;
        var (_, _, across, up) = Ellipse(figure);
        Assert.Equal((right - left) / 2, across, tolerance: 0.01);
        Assert.Equal((bottom - top) / 20, up, tolerance: 0.01);
    }

    [Fact]
    public void Circle_WhenLimitsAreOmitted_FitsInsideTheFigure()
    {
        var plot = new Plot { Axes = false };
        plot.Circle((0, 0), radius: 1);

        var figure = Draw(plot);

        // the centre is in the middle, and the edge stops a little short of the sides
        var (x, y, across, _) = Ellipse(figure);
        Assert.Equal((50, 50), (x, y));
        Assert.InRange(across, 40, 49);
    }

    [Fact]
    public void Segment_WhenLevelAndWithoutLimits_LeavesTheSameMarginAllRound()
    {
        var plot = new Plot { Axes = false };
        plot.Segment((0, 0), (100, 0));

        var figure = new SvgFigure(plot.ToSvg(width: 108, height: 100));

        // the margin is 4% of the 100 units, so the figure is 108 units by 8, and a unit is a pixel
        Assert.Equal((0, 0, 108, 8), figure.Frame);
        Assert.Equal([4, 4, 104, 4], Assert.Single(figure.Lines));
    }

    [Theory]
    [InlineData(1e17, 1)]
    [InlineData(-1e17, 1)]
    [InlineData(1, 1e17)]
    [InlineData(1e300, 1e300)]
    public void Scatter_WhenOneValueIsVeryLargeAndWithoutLimits_DrawsItInTheMiddle(double x, double y)
    {
        var plot = new Plot { Axes = false };
        plot.Scatter([x], [y]);

        var figure = Draw(plot);

        var dot = Assert.Single(figure.Shapes("circle"));
        Assert.Equal((0, 0, 100, 100), figure.Frame);
        Assert.Equal((50, 50), ((double)dot.Attribute("cx")!, (double)dot.Attribute("cy")!));
    }

    [Theory]
    [InlineData(1e6)]
    [InlineData(-1e9)]
    public void Segment_WhenMovedAndWithoutLimits_LooksTheSame(double distance)
    {
        var (here, there) = (new Plot { Axes = false }, new Plot { Axes = false });
        here.Segment((0, 0), (100, 50));
        there.Segment((distance, distance), (distance + 100, distance + 50));

        Assert.Equal(Draw(here).Lines, Draw(there).Lines);
        Assert.Equal(Draw(here).Frame, Draw(there).Frame);
    }

    [Theory]
    [InlineData(1e3)]
    [InlineData(1e12)]
    public void Marks_WhenTheyReachFarOutside_KeepTheirDirection(double far)
    {
        // y = x / 2 through the figure, as a line, a segment, an arrow and the lower edge of two areas
        var plot = SquarePlot();
        plot.Line([0, far], [0, far / 2]);
        plot.Segment((far, far / 2), (0, 0));
        plot.Arrow((-2 * far, -far), (4, 2));
        plot.FillBetween([0, far], [0, far / 2], [far, far]);
        plot.Polygon([(0, 0), (far, far / 2), (0, far)], PlotColor.Apricot);

        var figure = Draw(plot);

        // each unit is 10 pixels and y = 0 is at 100, so x + 2y = 200 all along it, and less above it
        // both numbers are rounded to 0.01
        Assert.Equal(3, figure.Lines.Length);
        Assert.All(figure.Lines.SelectMany(line => line.Chunk(2)), point => Assert.Equal(200, Sum(point), 0.016));

        double[][] band = [.. Assert.Single(figure.Bands).Chunk(2)];
        var corners = Corners(figure.Shapes("polygon").Last());
        double[][] polygon = [.. corners.Select(corner => new[] { corner.X, corner.Y })];
        Assert.All([band, polygon], area =>
        {
            Assert.Equal(2, area.Count(point => Math.Abs(Sum(point) - 200) < 0.016));
            Assert.All(area, point => Assert.True(Sum(point) < 200.016));
        });

        static double Sum(double[] point) => point[0] + 2 * point[1];
    }

    [Fact]
    public void Arrow_WhenItsTipIsFarAboveALowPlot_HasNoHeadInIt()
    {
        // 100 across and 1 up share a scale, so the figure is 800 by 8 pixels, lower than the head of an arrow
        var plot = new Plot { Axes = false, XLimits = (0, 100), YLimits = (0, 1) };
        plot.Arrow((50, 0.5), (50, 1000));

        var figure = new SvgFigure(plot.ToSvg(width: 800, height: 450));

        Assert.Equal(8, figure.Height);
        Assert.All(Corners(Assert.Single(figure.Shapes("polygon"))), corner => Assert.True(corner.Y < 0));
    }

    [Fact]
    public void Marks_WhenTheyAreFarOutside_AreLeftOut()
    {
        var plot = SquarePlot();
        plot.Line([1e3, 1e4], [1e3, 1e4]);
        plot.Segment((1e3, 0), (1e3, 10));
        plot.Arrow((1e3, 0), (1e3, 10));
        plot.FillBetween([1e3, 1e4], [0, 0], [1, 1]);
        plot.Polygon([(1e3, 0), (1e4, 0), (1e4, 1)]);

        Assert.Empty(Assert.Single(Draw(plot).Shapes("svg")).Elements());
    }

    [Fact]
    public void Scatter_WhenOnlyOneAxisHasLimits_LeavesThemAsTheyAre()
    {
        var plot = new Plot { Axes = false, XLimits = (0, 4e17) };
        plot.Scatter([1e17], [1]);

        // a quarter of the way across. The margin is 4% of 4e17 each way, so the figure is 100 by 8
        var figure = Draw(plot);
        var dot = Assert.Single(figure.Shapes("circle"));
        Assert.Equal((25, 4), ((double)dot.Attribute("cx")!, (double)dot.Attribute("cy")!));
    }

    [Theory]
    [InlineData(1e17, 1)]
    [InlineData(1e12, 0.001)]
    public void Segment_WhenShortAndFarFromZero_IsUprightInsideTheFigure(double x, double length)
    {
        var plot = new Plot { Axes = false };
        plot.Segment((x, 0), (x, length));

        // doubles near x are too far apart to show a margin of 4% of the length, so it has a wider one
        var line = Assert.Single(Draw(plot).Lines);
        Assert.Equal(line[0], line[2]);
        Assert.All(line, position => Assert.InRange(position, 1, 99));
    }

    [Fact]
    public void Arrow_WhenUprightAndWithoutLimits_KeepsItsWholeHeadInTheFigure()
    {
        var plot = new Plot { Axes = false };
        plot.Arrow((0, 0), (0, 10));

        var figure = new SvgFigure(plot.ToSvg());

        Assert.All(Corners(Assert.Single(figure.Shapes("polygon"))), corner =>
        {
            Assert.InRange(corner.X, figure.Frame.Left, figure.Frame.Right);
            Assert.InRange(corner.Y, figure.Frame.Top, figure.Frame.Bottom);
        });
    }

    [Theory]
    [InlineData(0, 100, "width")]
    [InlineData(100, -1, "height")]
    public void ToSvg_WhenSizeIsNotPositive_ThrowsWithoutAxesToo(int width, int height, string side)
    {
        Assert.Throws<ArgumentOutOfRangeException>(side, () => SquarePlot().ToSvg(width, height));
    }

    [Fact]
    public void Text_WhenDrawn_SitsAtItsPoint()
    {
        var plot = SquarePlot();
        plot.Text((5, 5), "7", PlotColor.White, size: 20);

        var text = Draw(plot).Text("7");

        // y places the bottom of the letters, and a capital 14 pixels tall needs to start 7 below the middle
        Assert.Equal("50", (string?)text.Attribute("x"));
        Assert.Equal("57", (string?)text.Attribute("y"));
        Assert.Equal("middle", (string?)text.Attribute("text-anchor"));
        Assert.Equal("#ffffff", (string?)text.Attribute("fill"));
    }

    [Fact]
    public void Polygon_WhenFillOrOutlineIsOmitted_DrawsOnlyTheOther()
    {
        var plot = SquarePlot();
        plot.Polygon([(0, 0), (4, 0), (0, 3)], fill: PlotColor.Apricot);
        plot.Polygon([(0, 0), (4, 0), (0, 3)], outline: PlotColor.Rust);
        plot.Polygon([(0, 0), (4, 0), (0, 3)]);

        var colors = Draw(plot).Shapes("polygon")
            .Select(shape => ((string?)shape.Attribute("fill"), (string?)shape.Attribute("stroke")));

        // the last would be invisible with neither, so it has an outline in ink
        Assert.Equal([("#ffd0a0", "none"), ("none", "#b04c06"), ("none", "#1b2140")], colors);
    }

    [Fact]
    public void Shapes_WhenMixedWithSeries_AreDrawnInTheOrderAdded()
    {
        var plot = SquarePlot();
        plot.Circle((5, 5), 1);
        plot.Scatter([5], [5]);
        plot.Rectangle((4, 4), 2, 2);

        var clip = Assert.Single(Draw(plot).Shapes("svg"));

        Assert.Equal(["ellipse", "circle", "polygon"], clip.Elements().Select(shape => shape.Name.LocalName));
    }

    [Fact]
    public void Shapes_WhenOnAxes_StretchThemToFit()
    {
        var plot = new Plot();
        plot.Scatter([0, 1], [0, 1]);
        plot.Rectangle((0, 0), width: 100, height: 50, fill: PlotColor.Apricot);

        var figure = new SvgFigure(plot.ToSvg());

        // it is filled down to 0, so it stands on the axis as a bar would
        var corners = Corners(Assert.Single(figure.Shapes("polygon")));
        Assert.All(corners, corner => Assert.InRange(corner.X, figure.Frame.Left, figure.Frame.Right));
        Assert.All(corners, corner => Assert.InRange(corner.Y, figure.Frame.Top, figure.Frame.Bottom));
        Assert.Equal(figure.Frame.Bottom, corners[0].Y);
    }

    [Fact]
    public void Shapes_WhenTheyCannotBeDrawn_ThrowAndLeavePlotUnchanged()
    {
        var plot = new Plot();

        var badPoint = Assert.Throws<ArgumentException>(() => plot.Segment((0, 0), (1, double.NaN)));
        Assert.StartsWith("The shape has a point at (1, NaN)", badPoint.Message);

        Assert.Throws<ArgumentException>(() => plot.Rectangle((0, 0), double.PositiveInfinity, 1));
        Assert.Throws<ArgumentException>("corners", () => plot.Polygon([(0, 0), (1, 1)]));
        Assert.Throws<ArgumentOutOfRangeException>("radius", () => plot.Circle((0, 0), -1));
        Assert.Throws<ArgumentOutOfRangeException>("width", () => plot.Segment((0, 0), (1, 1), width: 0));
        Assert.Throws<ArgumentOutOfRangeException>("size", () => plot.Text((0, 0), "a", size: 0));

        Assert.Empty(plot.Marks);
    }

    private static SvgFigure Draw(Plot plot) => new(plot.ToSvg(width: 100, height: 100));

    private static (double X, double Y)[] Corners(XElement polygon)
    {
        var numbers = ((string)polygon.Attribute("points")!).Split(' ')
            .Select(number => double.Parse(number, CultureInfo.InvariantCulture));

        return [.. numbers.Chunk(2).Select(pair => (pair[0], pair[1]))];
    }

    private static (double X, double Y, double Across, double Up) Ellipse(SvgFigure figure)
    {
        var ellipse = Assert.Single(figure.Shapes("ellipse"));

        return (Read("cx"), Read("cy"), Read("rx"), Read("ry"));

        double Read(string name) => (double)ellipse.Attribute(name)!;
    }
}
