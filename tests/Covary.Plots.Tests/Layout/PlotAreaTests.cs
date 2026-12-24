using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class PlotAreaTests
{
    [Fact]
    public void MapX_WhenValueIsAQuarterAlong_ReturnsAQuarterOfTheWidth()
    {
        var area = new PlotArea(Left: 60, Top: 20, Width: 400, Height: 200, new AxisRange(0, 8), new AxisRange(-2, 2));

        // 60 + 400 * 2/8 = 160
        Assert.Equal(160, area.MapX(2));
    }

    [Fact]
    public void MapY_WhenValueIsHigher_ReturnsASmallerPixel()
    {
        var area = new PlotArea(Left: 60, Top: 20, Width: 400, Height: 200, new AxisRange(0, 8), new AxisRange(-2, 2));

        // 1 is a quarter of the way down from 2 to -2, so 20 + 200 * 1/4 = 70
        Assert.Equal(70, area.MapY(1));
        Assert.Equal(20, area.MapY(2));
        Assert.Equal(220, area.MapY(-2));
    }

    [Fact]
    public void MapLine_WhenALineLeavesAndComesBack_CutsItFarOutside()
    {
        // one unit is one pixel, and y = 0 is at the bottom, 100 pixels down
        var area = new PlotArea(Left: 0, Top: 0, Width: 100, Height: 100, new AxisRange(0, 100), new AxisRange(0, 100));

        // up to the right and back to the left. The cut is 1000 outside, at x = 1100, half way up each piece
        var line = area.MapLine([(100, 0), (2100, 100), (100, 200)]);

        Assert.Equal([(100, 100), (1100, 50), (1100, -50), (100, -100)], line);
        Assert.Empty(area.MapLine([(1200, 0), (1300, 100)]));
    }

    [Fact]
    public void MapLine_WhenAClosedOutlineIsAllAroundTheFrame_KeepsTheFrameInside()
    {
        var area = new PlotArea(Left: 0, Top: 0, Width: 100, Height: 100, new AxisRange(0, 100), new AxisRange(0, 100));

        var outline = area.MapLine([(-1e6, -1e6), (1e6, -1e6), (0, 1e7)], closed: true);

        // the four corners of the frame, each moved out by 1000 both ways
        Assert.Equal(
            [(-1000, -1000), (-1000, 1100), (1100, -1000), (1100, 1100)],
            outline.Select(point => (Math.Round(point.X, 6), Math.Round(point.Y, 6))).Distinct().Order());
    }
}
