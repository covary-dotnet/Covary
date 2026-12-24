using Covary.Plots.Marks;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

// the shapes, placed in the same units as the data
public sealed partial class Plot
{
    /// <summary>Joins two points with a straight line, in ink unless it has a colour. The width is in pixels.</summary>
    public void Segment(
        (double X, double Y) from,
        (double X, double Y) to,
        PlotColor? color = null,
        double width = 2)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);

        Add(new Segment(from, to, color ?? PlotColor.Ink, width));
    }

    /// <summary>
    /// Draws a line with a head at the second point, in ink unless it has a colour. An arrow of no length is not drawn.
    /// </summary>
    public void Arrow((double X, double Y) from, (double X, double Y) to, PlotColor? color = null) =>
        Add(new Arrow(from, to, color ?? PlotColor.Ink));

    /// <summary>
    /// Draws a circle, which is round when Axes is false or EqualScales is true. Otherwise $x$ and $y$ have their own
    /// scales, and it is stretched to match them.
    /// </summary>
    /// <remarks>With no fill and no outline, it is outlined in ink.</remarks>
    public void Circle(
        (double X, double Y) center,
        double radius,
        PlotColor? fill = null,
        PlotColor? outline = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(radius);
        RejectLog(LogX || LogY, "A circle");

        Add(new Circle(center, radius, fill, outline));
    }

    /// <summary>
    /// Draws a rectangle up and to the right of a corner. A negative width goes left, and a negative height goes down.
    /// </summary>
    /// <remarks>With no fill and no outline, it is outlined in ink.</remarks>
    public void Rectangle(
        (double X, double Y) corner,
        double width,
        double height,
        PlotColor? fill = null,
        PlotColor? outline = null)
    {
        var (left, bottom) = corner;
        var (right, top) = (left + width, bottom + height);

        Polygon([(left, bottom), (right, bottom), (right, top), (left, top)], fill, outline);
    }

    /// <summary>Joins the corners in order, and the last one to the first.</summary>
    /// <remarks>With no fill and no outline, it is outlined in ink.</remarks>
    public void Polygon(
        ReadOnlySpan<(double X, double Y)> corners,
        PlotColor? fill = null,
        PlotColor? outline = null)
    {
        if (corners.Length < 3) throw new ArgumentException("At least three corners are required", nameof(corners));

        Add(new Polygon(corners.ToArray(), fill, outline));
    }

    /// <summary>
    /// Writes some text with its middle at a point, in ink unless it has a colour. The size is in pixels. The axes only
    /// make room for that point, so set the limits if long text is cut off at the edge.
    /// </summary>
    public void Text((double X, double Y) middle, string text, PlotColor? color = null, double size = 16)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(size);

        Add(new Text(middle, text, color ?? PlotColor.Ink, size));
    }

    private void Add(Shape shape)
    {
        foreach (var (x, y) in shape.Points)
        {
            if (!XScale.CanHold(x) || !YScale.CanHold(y))
                throw new ArgumentException(
                    $"The shape has a point at ({x}, {y}), but x must be {XScale.Allowed}, and y {YScale.Allowed}");
        }

        _marks.Add(shape);
    }
}
