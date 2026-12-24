namespace Covary.Plots.Layout;

/// <summary>
/// The rectangle of pixels that holds the data, and the map from data to pixels. X and Y are the positions of its
/// edges on the scales.
/// </summary>
internal sealed record PlotArea(double Left, double Top, double Width, double Height, AxisRange X, AxisRange Y)
{
    // Chrome stops drawing some shapes that reach beyond about 1e10 pixels, so stop short of that
    private const double FurthestPixel = 1e9;

    // in pixels, so far out that the head of an arrow that is cut stays hidden, however low the plot is
    private const double CutDistance = 1000;

    public AxisScale XScale { get; init; } = AxisScale.Linear;

    public AxisScale YScale { get; init; } = AxisScale.Linear;

    public double Right => Left + Width;

    public double Bottom => Top + Height;

    public double MapX(double x) => KeepDrawable(PixelX(x));

    public double MapY(double y) => KeepDrawable(PixelY(y));

    /// <summary>
    /// Maps joined points, and cuts off what is far outside. Pulling in only the end of a slanted line would turn
    /// it. With closed, the last point is joined to the first.
    /// </summary>
    public List<(double X, double Y)> MapLine(IEnumerable<(double X, double Y)> points, bool closed = false)
    {
        // Sutherland-Hodgman clipping cuts along one side after the other. A line that leaves and comes back follows
        // the cut in between, where nobody sees it, so it stays in one piece
        List<(double X, double Y)> line = [.. points.Select(point => (PixelX(point.X), PixelY(point.Y)))];
        line = Cut(line, closed, point => point.X - (Left - CutDistance));
        line = Cut(line, closed, point => Right + CutDistance - point.X);
        line = Cut(line, closed, point => point.Y - (Top - CutDistance));

        return Cut(line, closed, point => Bottom + CutDistance - point.Y);
    }

    /// <summary>Keeps the part of a line where the distance inside one side is not negative.</summary>
    private static List<(double X, double Y)> Cut(
        List<(double X, double Y)> line,
        bool closed,
        Func<(double X, double Y), double> distanceInside)
    {
        var kept = new List<(double X, double Y)>();
        if (line.Count == 0) return kept;

        var previous = closed ? line[^1] : line[0];
        foreach (var point in line)
        {
            var isInside = distanceInside(point) >= 0;
            if (isInside != distanceInside(previous) >= 0)
            {
                // from 1 inside to 3 outside, the side is a quarter of the way along
                var (from, to) = isInside ? (point, previous) : (previous, point);
                var t = distanceInside(from) / (distanceInside(from) - distanceInside(to));
                kept.Add((from.X + t * (to.X - from.X), from.Y + t * (to.Y - from.Y)));
            }

            if (isInside) kept.Add(point);
            previous = point;
        }

        return kept;
    }

    private double PixelX(double x)
    {
        // fraction = how far x is along the axis, from 0 at X.Min to 1 at X.Max
        // pixel = Left + Width * fraction
        var fraction = (XScale.Position(x) - X.Min) / X.Width;

        return KeepFinite(Left + Width * fraction);
    }

    private double PixelY(double y)
    {
        // SVG measures y downwards from the top of the page, but larger values belong higher up
        // so measure the fraction down from Y.Max instead of up from Y.Min
        var fraction = (Y.Max - YScale.Position(y)) / Y.Width;

        return KeepFinite(Top + Height * fraction);
    }

    /// <summary>A line across the whole plot has infinite ends, which cannot be cut.</summary>
    private static double KeepFinite(double pixel) => double.IsInfinity(pixel) ? KeepDrawable(pixel) : pixel;

    private static double KeepDrawable(double pixel) => Math.Clamp(pixel, -FurthestPixel, FurthestPixel);
}
