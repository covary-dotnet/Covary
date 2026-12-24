using System.Text;
using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.Rendering.SvgWriter;

namespace Covary.Plots.Rendering;

// draws the series, their error bars and box plots
internal sealed partial class PlotRenderer
{
    private void DrawSeries(Series series)
    {
        switch (series.Kind)
        {
            case SeriesKind.Line: DrawLine(series); break;
            case SeriesKind.Scatter or SeriesKind.ErrorBars: DrawScatter(series); break;
            case SeriesKind.Band: DrawBand(series); break;
            case SeriesKind.Bars or SeriesKind.Boxes: DrawBars(series); break;
        }
    }

    private void DrawLine(Series series)
    {
        foreach (var run in series.Runs())
        {
            var points = _area.MapLine(series.X[run].Zip(series.Upper[run]));
            if (points.Count == 0) continue;

            // M moves to the first point, and each L draws a straight line to the next
            // a point between two gaps has no neighbour, so a thicker line back to itself with round ends makes a dot
            if (points.Count == 1 && series.Dashed) DrawRing(points[0].X, points[0].Y, series.Color);
            else if (points.Count == 1) DrawStroke($"M{Pixel(points[0])}L{Pixel(points[0])}", series.Color, width: 5);
            else DrawStroke("M" + string.Join("L", points.Select(Pixel)), series.Color, dashed: series.Dashed);
        }
    }

    private void DrawScatter(Series series)
    {
        foreach (var (x, y) in series.X.Zip(series.Upper))
        {
            if (!double.IsNaN(y)) DrawPoint(series, _area.MapX(x), _area.MapY(y));
        }
    }

    private void DrawBand(Series series)
    {
        foreach (var run in series.Runs())
        {
            // SVG fills the inside of a closed outline, so trace all the way round the band:
            // left to right along the top, then right to left along the bottom. Z closes the left side
            //
            //   u0 -> u1 -> u2
            //   ^            |
            //   |            v
            //   l0 <- l1 <- l2
            //
            // going left to right both times would cross the band and fill the shape of a bow tie
            var top = series.X[run].Zip(series.Upper[run]);
            var bottom = series.X[run].Zip(series.Lower[run]).Reverse();
            var outline = _area.MapLine(top.Concat(bottom), closed: true);

            if (outline.Count > 0) DrawArea(series, "M" + string.Join("L", outline.Select(Pixel)) + "Z");
        }
    }

    private void DrawBars(Series series)
    {
        // only the bars of a histogram touch. Bars and BoxPlot leave more space than this
        var barsTouch = series.X.Length > 1 && series.BarWidth > 0.9 * BarLayout.SmallestGap(series.X);

        // two bars of the same height would look like one, so leave a pixel between them
        // with bars under 6 pixels wide, so many pale lines would fade the whole histogram
        var gap = barsTouch && _area.Width * series.BarWidth / _area.X.Width >= 6 ? 1 : 0;

        // one path holds every bar, so narrow ones are filled together and no pale line shows where they meet
        var path = new StringBuilder();
        foreach (var (x, lower, upper) in series.X.Zip(series.Lower, series.Upper))
        {
            if (double.IsNaN(upper)) continue;

            var left = _area.MapX(x - series.BarWidth / 2);
            var right = _area.MapX(x + series.BarWidth / 2) - gap;

            // a bar far thinner than a pixel would be too faint to see
            right = Math.Max(right, left + 1);

            var bottom = Number(_area.MapY(lower));
            path.Append($"M{Number(left)} {bottom}V{Number(_area.MapY(upper))}H{Number(right)}V{bottom}Z");
        }

        DrawArea(series, path.ToString());
    }

    private void DrawErrorBars(ErrorBars bars)
    {
        var ends = bars.Intervals.Select(interval => (ToPixels(interval.Lower), ToPixels(interval.Upper)));

        DrawCappedBars(ends, bars.Color, bars.Horizontal);
    }

    private void DrawBoxPlot(BoxPlot plot)
    {
        var whiskers = new StringBuilder();
        var medians = new StringBuilder();
        for (var i = 0; i < plot.Boxes.Length; i++)
        {
            var box = plot.Boxes[i];
            AppendWhisker(i, box.LowerQuartile, box.LowerWhisker);
            AppendWhisker(i, box.UpperQuartile, box.UpperWhisker);
            medians.Append(Across(i, box.Median, BarLayout.BoxWidth));

            foreach (var outlier in box.Outliers) DrawDot(_area.MapX(i), _area.MapY(outlier), plot.Color);
        }

        DrawStroke(whiskers.ToString(), plot.Color, width: 1.5);
        DrawStroke(medians.ToString(), PlotColor.Ink);

        void AppendWhisker(int x, double from, double to) =>
            whiskers.Append($"M{Point(x, from)}L{Point(x, to)}{Across(x, to, BarLayout.BoxWidth / 2)}");

        string Across(int x, double y, double width) => $"M{Point(x - width / 2, y)}L{Point(x + width / 2, y)}";
    }
}
