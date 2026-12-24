using System.Numerics;
using System.Text;
using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.Rendering.SvgWriter;
using RectangleF = System.Drawing.RectangleF;

namespace Covary.Plots.Rendering;

/// <summary>Draws a plot as SVG. Later shapes cover earlier ones, so the order of the calls matters.</summary>
// the other parts of this class use what is in this file, and nothing from each other
internal sealed partial class PlotRenderer
{
    // the head of a single arrow, in pixels
    private const float HeadLength = 13;
    private const float HeadWidth = 11;

    private readonly SvgWriter _svg;
    private readonly Plot _plot;
    private readonly PlotLayout _layout;
    private readonly PlotArea _area;

    /// <summary>The box around the label of each contour line that has room for one, in pixels.</summary>
    private readonly Dictionary<ContourLine, RectangleF> _contourLabels = [];

    private PlotRenderer(SvgWriter svg, Plot plot, PlotLayout layout)
    {
        _svg = svg;
        _plot = plot;
        _layout = layout;
        _area = layout.Area;
    }

    public static string Render(Plot plot, int width, int height)
    {
        var layout = PlotLayout.Create(plot, width, height);

        return Write(svg => Draw(svg, plot, layout));
    }

    /// <summary>Draws a plot as an svg element. In a figure with several, its place says where that goes.</summary>
    public static void Draw(
        SvgWriter svg,
        Plot plot,
        PlotLayout layout,
        params ReadOnlySpan<(string Name, string Value)> place)
    {
        svg.StartDocument(layout.Width, layout.Height, place);

        var renderer = new PlotRenderer(svg, plot, layout);
        if (plot.Axes) renderer.DrawWithAxes();
        else renderer.DrawWithoutAxes();

        svg.EndElement();
    }

    private void DrawWithoutAxes()
    {
        if (_plot.Title is { } title) _svg.WriteTitle(title);

        DrawClippedMarks();
    }

    private void DrawWithAxes()
    {
        _svg.WriteElement("rect", ("width", "100%"), ("height", "100%"), ("fill", "#fff"));

        DrawGrid();
        DrawClippedMarks();
        DrawAxes();
        DrawTickLabels();
        DrawTitles();
        DrawLegend();
        if (_layout.ColorKey is { } key) DrawColorKey(key);
    }

    private void DrawGrid()
    {
        foreach (var tick in _layout.XTicks)
        {
            DrawGridLine($"M{Number(_area.MapX(tick.Value))} {Number(_area.Top)}V{Number(_area.Bottom)}");
        }

        foreach (var tick in _layout.YTicks)
        {
            DrawGridLine($"M{Number(_area.Left)} {Number(_area.MapY(tick.Value))}H{Number(_area.Right)}");
        }
    }

    private void DrawGridLine(string path) => _svg.WriteElement("path", ("d", path), ("stroke", "#e5e5e5"));

    /// <summary>Draws every mark, hiding the parts outside the plot area.</summary>
    private void DrawClippedMarks()
    {
        // a nested svg hides whatever falls outside its own edges
        // its viewBox repeats the rectangle, so coordinates mean the same inside as outside
        var (left, top, width, height) =
            (Number(_area.Left), Number(_area.Top), Number(_area.Width), Number(_area.Height));

        _svg.StartElement(
            "svg",
            ("x", left),
            ("y", top),
            ("width", width),
            ("height", height),
            ("viewBox", $"{left} {top} {width} {height}"));

        // before anything is drawn, so that arrows can keep clear of a label that is added after them
        PlaceContourLabels();
        foreach (var mark in _plot.Marks)
        {
            switch (mark)
            {
                case HeatMap map: DrawHeatMap(map); break;
                case Contours contours: DrawContours(contours); break;
                case ArrowField field: DrawArrowField(field); break;
                case Series series: DrawSeries(series); break;
                case ErrorBars bars: DrawErrorBars(bars); break;
                case BoxPlot boxes: DrawBoxPlot(boxes); break;
                case Shape shape: DrawShape(shape); break;
            }
        }

        _svg.EndElement();
    }

    private void DrawStroke(string path, PlotColor color, double width = 2, bool dashed = false)
    {
        // two dashes and the gap between them just fill the 14 pixels of a line in the legend
        (string, string)[] dashes = dashed ? [("stroke-dasharray", "4 6")] : [];

        _svg.WriteElement(
            "path",
            [
                ("d", path),
                ("fill", "none"),
                ("stroke", color.ToString()),
                ("stroke-width", Number(width)),
                ("stroke-linecap", "round"),
                ("stroke-linejoin", "round"),
                .. dashes,
            ]);
    }

    private void DrawCappedBars(IEnumerable<(Vector2 From, Vector2 To)> bars, PlotColor color, bool horizontal = false)
    {
        // a cap reaches 5 pixels to each side of its bar, just past a dot, so that even a very short bar can be seen
        var cap = horizontal ? new Vector2(0, 5) : new Vector2(5, 0);

        var path = new StringBuilder();
        foreach (var (from, to) in bars)
        {
            path.Append($"M{Pixel(from)}L{Pixel(to)}");
            path.Append($"M{Pixel(from - cap)}L{Pixel(from + cap)}M{Pixel(to - cap)}L{Pixel(to + cap)}");
        }

        DrawStroke(path.ToString(), color, width: 1.5);
    }

    private void DrawDot(double x, double y, PlotColor color) => _svg.WriteElement(
        "circle",
        ("cx", Number(x)),
        ("cy", Number(y)),
        ("r", "4"),
        ("fill", color.ToString()));

    // half of the outline is outside the radius, so a ring is as large as a dot
    private void DrawRing(double x, double y, PlotColor color) => _svg.WriteElement(
        "circle",
        ("cx", Number(x)),
        ("cy", Number(y)),
        ("r", "3"),
        ("fill", "none"),
        ("stroke", color.ToString()),
        ("stroke-width", "2"));

    private void DrawPoint(Series series, double x, double y)
    {
        if (series.Dashed) DrawRing(x, y, series.Color);
        else DrawDot(x, y, series.Color);
    }

    private void DrawArea(Series series, string path)
    {
        if (series.Kind == SeriesKind.Band) DrawFill(path, series.Color);
        else DrawBlocks(path, series.Color);

        if (series.Dashed) DrawStroke(path, series.Color, width: 1.5, dashed: true);
    }

    // the outline is there for a point between two gaps, which has height but no width to fill
    // opacity fades the finished shape. Fading the fill and outline separately would darken the edge where they overlap
    private void DrawFill(string path, PlotColor color) => _svg.WriteElement(
        "path",
        ("d", path),
        ("fill", color.ToString()),
        ("stroke", color.ToString()),
        ("opacity", "0.2"));

    // see-through enough to show the grid and a second set of bars behind, but much stronger than a band
    // no outline, because it would close the gaps between thin bars
    private void DrawBlocks(string path, PlotColor color) => _svg.WriteElement(
        "path",
        ("d", path),
        ("fill", color.ToString()),
        ("fill-opacity", "0.6"));

    /// <summary>
    /// The head is a triangle from the tip back to its base. Gives the middle of the base, and the step from there to
    /// one end of it. A size of 1 is the head of a single arrow.
    /// </summary>
    private static (Vector2 Middle, Vector2 Side) ArrowHead(Vector2 start, Vector2 tip, float size)
    {
        // one pixel along the arrow is (x, y), so a quarter turn gives one pixel across it, (-y, x)
        var along = (tip - start) / Vector2.Distance(start, tip);
        var across = new Vector2(-along.Y, along.X);

        return (tip - size * HeadLength * along, size * HeadWidth / 2 * across);
    }

    private void DrawAxes()
    {
        // down the left side, then along the bottom
        var path = $"M{Number(_area.Left)} {Number(_area.Top)}V{Number(_area.Bottom)}H{Number(_area.Right)}";

        _svg.WriteElement("path", ("d", path), ("fill", "none"), ("stroke", PlotColor.Ink.ToString()));
    }

    private void DrawTickLabels()
    {
        foreach (var tick in _layout.XTicks)
        {
            _svg.DrawText(tick.Label, _area.MapX(tick.Value), _area.Bottom + 18, "middle");
        }

        foreach (var tick in _layout.XGroups)
        {
            _svg.DrawText(tick.Group, _area.MapX(tick.Value), _area.Bottom + 34, "middle");
        }

        // y places the bottom of the digits. They are about 8 pixels tall, so move down 4 to centre them on the tick
        foreach (var tick in _layout.YTicks)
        {
            _svg.DrawText(tick.Label, _area.Left - PlotLayout.TickLabelGap, _area.MapY(tick.Value) + 4, "end");
        }
    }

    private void DrawTitles()
    {
        if (_plot.Title is { } title) _svg.DrawText(title, _layout.Width / 2, 26, "middle", _layout.TitleSize);

        if (_plot.XLabel is { } xLabel)
        {
            var y = _area.Bottom + 40 + Margins.GroupsHeight(_layout.XTicks);
            _svg.DrawText(xLabel, _layout.XLabelMiddle, y, "middle");
        }

        if (_plot.YLabel is { } yLabel)
        {
            // turn the text a quarter turn about its own centre, so that it reads up the side of the plot
            const double x = 16;
            var y = _layout.YLabelMiddle;
            _svg.DrawText(yLabel, x, y, "middle", transform: $"rotate(-90 {Number(x)} {Number(y)})");
        }
    }

    private void DrawLegend()
    {
        var left = _area.Left;
        var right = left + 14;
        var middle = (left + right) / 2;

        // the middle of the first row, moved up a little to leave a gap between the last row and the data
        var y = PlotLayout.TitleHeight + PlotLayout.LegendRowHeight / 2 - 4;

        foreach (var series in _plot.Series)
        {
            if (series.Label is null) continue;

            var block = Block(left, y - 5, right, y + 5);

            // a small sample of the real thing, so a line and its band can share a colour and still be told apart
            switch (series.Kind)
            {
                case SeriesKind.Line:
                    DrawStroke($"M{Number(left)} {Number(y)}H{Number(right)}", series.Color, dashed: series.Dashed);
                    break;
                case SeriesKind.Scatter: DrawPoint(series, middle, y); break;
                case SeriesKind.ErrorBars:
                    var dot = new Vector2((float)middle, (float)y);
                    var reach = new Vector2(0, 6);
                    DrawPoint(series, middle, y);
                    DrawCappedBars([(dot + reach, dot - reach)], series.Color);
                    break;
                case SeriesKind.Band or SeriesKind.Bars or SeriesKind.Boxes: DrawArea(series, block); break;
            }

            _svg.DrawText(series.Label, left + PlotLayout.LegendTextIndent, y + 4, "start");
            y += PlotLayout.LegendRowHeight;
        }
    }

    private static string Block(double left, double top, double right, double bottom) =>
        $"M{Number(left)} {Number(top)}H{Number(right)}V{Number(bottom)}H{Number(left)}Z";

    private Vector2 ToPixels((double X, double Y) point) =>
        new((float)_area.MapX(point.X), (float)_area.MapY(point.Y));

    private string Point(double x, double y) => $"{Number(_area.MapX(x))} {Number(_area.MapY(y))}";

    private static string Pixel((double X, double Y) pixel) => $"{Number(pixel.X)} {Number(pixel.Y)}";

    private static string Pixel(Vector2 pixel) => $"{Number(pixel.X)} {Number(pixel.Y)}";
}
