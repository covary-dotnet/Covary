using Covary.Plots.Marks;

namespace Covary.Plots.Tests;

public class PlotContourTests
{
    [Fact]
    public void Contours_WhenHeightIsXPlusY_AreStraightLinesAtRoundHeights()
    {
        var lines = Contours((x, y) => x + y, (0, 5), (0, 5));

        // 0 and 10 are round too, but each of them is a single corner
        Assert.Equal(["2", "4", "6", "8"], lines.Select(line => line.Level.Label));
        foreach (var line in lines)
        {
            Assert.All(Ends(line), end => Assert.Equal(line.Level.Value, end.X + end.Y, tolerance: 1e-12));
        }

        // the line x + y = 2 runs from (0, 2) to (2, 0)
        Assert.Equal(0, Ends(lines[0]).Min(end => end.X));
        Assert.Equal(2, Ends(lines[0]).Max(end => end.X), tolerance: 1e-12);

        // and x + y = 8 from the top edge at (3, 5) to the right edge at (5, 3)
        Assert.Equal(5, Ends(lines[3]).Max(end => end.Y));
        Assert.Equal(5, Ends(lines[3]).Max(end => end.X));
    }

    [Fact]
    public void Contours_WhenHeightIsTheSquaredDistance_AreCircles()
    {
        var lines = Contours((x, y) => x * x + y * y, (-2, 2), (-2, 2));

        Assert.Equal(["2", "4", "6"], lines.Select(line => line.Level.Label));

        // a cell is h = 0.04 wide. Between its corners x^2 is taken as straight, which is too high by at most h^2 / 4
        // so the line is drawn where x^2 + y^2 is up to 0.0004 below its level
        foreach (var line in lines)
        {
            var tooLow = Ends(line).Select(end => line.Level.Value - (end.X * end.X + end.Y * end.Y));
            Assert.All(tooLow, amount => Assert.InRange(amount, -1e-12, 0.0004 + 1e-12));
        }

        // the circle of radius sqrt(2) lies inside the square, so it closes: every end is shared by two pieces
        // or by four, where it passes through the corner of a cell, such as (1, 1)
        var joints = Ends(lines[0]).GroupBy(end => (Math.Round(end.X, 9), Math.Round(end.Y, 9)));
        Assert.All(joints, joint => Assert.Equal(0, joint.Count() % 2));
    }

    [Theory]
    [InlineData(0.5, 0.6, new[] { "0.6", "0.7", "0.8", "0.9", "1.0" })]
    [InlineData(0.6, 0.6, new[] { "0.7", "0.8", "0.9", "1.0", "1.1" })] // 6 * 0.1 is 0.6000000000000001 in doubles
    [InlineData(-0.6, -0.6, new[] { "-1.1", "-1.0", "-0.9", "-0.8", "-0.7" })]
    [InlineData(0.3 - 0.1 - 0.2, 1, new[] { "0.2", "0.4", "0.6", "0.8" })] // -2.8e-17 in doubles
    public void Contours_WhenFlatGroundIsAtARoundHeight_HaveNoLineThere(double ground, double hill, string[] expected)
    {
        // a hill or a pit of radius 1, with flat ground around it
        var lines = Contours((x, y) => ground + hill * Math.Max(0, 1 - x * x - y * y), (-2, 2), (-2, 2));

        Assert.Equal(expected, lines.Select(line => line.Level.Label));
    }

    [Fact]
    public void Contours_WhenFlatGroundIsAtAnyTenth_AreAtTheTenthsBetweenItAndTheTop()
    {
        for (var ground = -10; ground <= 10; ground++)
        {
            // a hill 4, 5 or 6 tenths high, on one side of the square
            var top = ground + 4 + Math.Abs(ground) % 3;
            var lines = Contours((x, y) => (x < 0.5 ? ground : top) / 10.0, (0, 1), (0, 1));

            var levels = lines.Select(line => Math.Round(10 * line.Level.Value, 9));
            Assert.Equal(Enumerable.Range(ground + 1, top - ground - 1).Select(tenths => (double)tenths), levels);
        }
    }

    [Theory]
    [InlineData(0.6 - 1e-9, "0.6")]
    [InlineData(1e6 - 1e-6, "1000000.0")]
    public void Contours_WhenGroundIsJustBelowARoundHeight_HaveALineThere(double ground, string expected)
    {
        var lines = Contours((x, y) => ground + 0.6 * x, (0, 1), (0, 1));

        Assert.Equal(expected, lines[0].Level.Label);
        Assert.NotEmpty(lines[0].Pieces);
    }

    [Theory]
    [InlineData(1, 2)] // from -1 to 4.4e10
    [InlineData(1, 1.001)] // from -0.001
    [InlineData(-1, 2)]
    public void Contours_WhenTheGroundIsVerySteep_KeepTheLineNearTheLowestOrHighestHeight(double sign, double level)
    {
        var lines = Contours((x, y) => sign * (Math.Exp(x * x + y * y) - level), (-3.5, 3.5), (-3.5, 3.5));

        // exp(x^2 + y^2) reaches the level on a small circle around the middle
        Assert.NotEmpty(Assert.Single(lines, line => line.Level.Value == 0).Pieces);
    }

    [Fact]
    public void Contours_WhenACellIsASaddle_JoinTheCornersThatMatchItsMiddle()
    {
        // whole numbers are the corners of the cells, and the heights alternate like a chessboard
        //   9 --- 1
        //   |     |
        //   1 --- 9
        var lines = Contours((x, y) => (x + y) % 2 == 0 ? 1 : 9, (0, 100), (0, 100));

        // the middle is 5. At 4 that is high like the 9s, so the lines cut off the 1s at the lower left and upper right
        // from 1 to 9, a height of 4 is 3/8 = 0.375 of the way
        var four = lines.Single(line => line.Level.Label == "4").Pieces;
        Assert.Equal([new ContourPiece((0, 0.375), (0.375, 0)), new ContourPiece((1, 0.625), (0.625, 1))], four[..2]);

        // at 6 the middle is low like the 1s, so the lines cut off the 9s
        var six = lines.Single(line => line.Level.Label == "6").Pieces;
        Assert.Equal([new ContourPiece((0.625, 0), (1, 0.375)), new ContourPiece((0.375, 1), (0, 0.625))], six[..2]);
    }

    [Fact]
    public void Contours_WhenLabeled_HaveTheLabelWhereTheGroundIsFlattest()
    {
        var saddle = Contours((x, y) => x * x - y * y, (-2, 2), (-2, 2));

        // the slope is 2 * sqrt(x^2 + y^2), so the flattest point of a line is the one nearest to the middle
        // that is (-sqrt(2), 0) or (sqrt(2), 0) at a height of 2, and the middle itself at 0. A cell is 0.04 wide
        Assert.Equal(["-2", "0", "2"], saddle.Select(line => line.Level.Label));
        Assert.Equal(0, DistanceToMiddle(saddle[1]), tolerance: 0.06);
        Assert.Equal(Math.Sqrt(2), DistanceToMiddle(saddle[2]), tolerance: 0.06);

        // x + y^2 always rises by 1 along x, and by 2y along y, so its line at 0 is flattest where y = 0
        // turned on its side, x^2 + y is flattest where x = 0. Both of those places are in the middle too
        var sideways = Contours((x, y) => x + y * y, (-2, 2), (-2, 2)).Single(line => line.Level.Value == 0);
        var upright = Contours((x, y) => x * x + y, (-2, 2), (-2, 2)).Single(line => line.Level.Value == 0);
        Assert.Equal(0, DistanceToMiddle(sideways), tolerance: 0.06);
        Assert.Equal(0, DistanceToMiddle(upright), tolerance: 0.06);

        double DistanceToMiddle(ContourLine line) => double.Hypot(line.LabelAt!.Value.X, line.LabelAt.Value.Y);
    }

    [Fact]
    public void Contours_WhenALineIsOnlyNearTheEdge_HaveNoLabelOnIt()
    {
        var lines = Contours((x, y) => x * x + y * y, (-2, 2), (-2, 2));

        // labels stay within 1.6 of the middle each way, where the height is at most 1.6^2 + 1.6^2 = 5.12
        Assert.Equal([true, true, false], lines.Select(line => line.LabelAt is not null)); // 2, 4 and 6
    }

    [Fact]
    public void Contours_WhenDrawn_ReachBothSidesAndStopAroundTheirLabels()
    {
        var plot = new Plot();
        plot.Contours((x, y) => 100 * y, (0, 1), (0, 1));

        var figure = new SvgFigure(plot.ToSvg());
        var label = figure.Text("40");
        var (x, y) = ((double)label.Attribute("x")!, (double)label.Attribute("y")! - 4);

        // the heights are 20, 40, 60 and 80, and 40 is 144 pixels up the 360 from 400
        var ends = figure.Lines[1].Chunk(2).ToArray();
        Assert.Equal(256, y);
        Assert.All(ends, end => Assert.Equal(256, end[1]));
        Assert.Equal(figure.Frame.Left, ends.Min(end => end[0]));
        Assert.Equal(figure.Frame.Right, ends.Max(end => end[0]));

        // two digits are about 14 pixels wide, so the line keeps at least 7 away from the middle of them
        Assert.All(ends, end => Assert.True(Math.Abs(end[0] - x) > 7));
    }

    [Fact]
    public void Contours_WhenLabelsWouldOverlap_LeaveSomeOutAndDrawThoseLinesWhole()
    {
        // the lines at 0.2, 0.4, 0.6 and 0.8 are close together on a figure as wide as a phone
        var plot = new Plot();
        plot.Contours((x, y) => Math.Exp(-(x * x + y * y) / 2), (-3, 3), (-3, 3));

        var figure = new SvgFigure(plot.ToSvg(width: 375, height: 300));
        var labels = Labels(figure);

        Assert.InRange(labels.Length, 1, 3);
        Assert.Equal(4, figure.Lines.Length);

        // three characters are about 20 pixels wide, and the digits are about 12 tall with some space
        for (var i = 0; i < labels.Length; i++)
        {
            Assert.All(labels[..i], other =>
                Assert.True(Math.Abs(other.X - labels[i].X) > 20 || Math.Abs(other.Y - labels[i].Y) > 12));
        }

        // a line without its label has no gap, so it holds two ends for every piece
        var whole = Assert.IsType<Contours>(Assert.Single(plot.Marks)).Lines
            .Zip(figure.Lines, (line, drawn) => drawn.Length == 4 * line.Pieces.Count);
        Assert.Equal(4 - labels.Length, whole.Count(isWhole => isWhole));
    }

    [Fact]
    public void Contours_WhenALabelWouldBeCutOff_LeaveItOut()
    {
        var plot = new Plot();
        plot.Contours((x, y) => 1e6 + x + y, (0, 1), (0, 1));

        var figure = new SvgFigure(plot.ToSvg(width: 300, height: 300));
        var labels = Labels(figure);

        // 1000001.0 has nine characters of about 7 pixels, so it reaches about 32 pixels each way
        Assert.NotEmpty(labels);
        Assert.All(labels, label => Assert.InRange(label.X, figure.Frame.Left + 32, figure.Frame.Right - 32));
    }

    [Fact]
    public void Contours_WhenOverAHeatMap_MatchTheLabelsOnItsKey()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x * x + y * y, (-2, 2), (-2, 2));
        plot.Contours((x, y) => x * x + y * y, (-2, 2), (-2, 2));

        var figure = new SvgFigure(plot.ToSvg());
        var key = figure.Shapes("text").Where(text => (string?)text.Attribute("text-anchor") == "start");

        Assert.Equal(["0", "2", "4", "6", "8"], key.Select(text => text.Value));
        Assert.Equal(3, figure.Lines.Length);
    }

    [Fact]
    public void Contours_WhenThereIsNothingToFollow_Throw()
    {
        var plot = new Plot();

        var infinite = Assert.Throws<ArgumentException>(() => plot.Contours((x, y) => Math.Log(x * y), (0, 1), (1, 2)));
        Assert.StartsWith("f(0, 1)", infinite.Message);

        Assert.Throws<ArgumentException>("f", () => plot.Contours((x, y) => 3, (0, 1), (0, 1)));
        Assert.Empty(plot.Marks);
    }

    private static ContourLine[] Contours(
        Func<double, double, double> f,
        (double Min, double Max) x,
        (double Min, double Max) y)
    {
        var plot = new Plot();
        plot.Contours(f, x, y);

        return Assert.IsType<Contours>(Assert.Single(plot.Marks)).Lines;
    }

    /// <summary>The middle of each label on a line, in pixels.</summary>
    private static (double X, double Y)[] Labels(SvgFigure figure) =>
    [
        .. figure.Shapes("svg").Single().Elements()
            .Where(shape => shape.Name.LocalName == "text")
            .Select(text => ((double)text.Attribute("x")!, (double)text.Attribute("y")! - 4))
    ];

    private static IEnumerable<(double X, double Y)> Ends(ContourLine line) =>
        line.Pieces.SelectMany(piece => new[] { piece.From, piece.To });
}
