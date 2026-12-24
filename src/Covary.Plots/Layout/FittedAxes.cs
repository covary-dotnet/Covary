using Covary.Plots.Marks;

namespace Covary.Plots.Layout;

/// <summary>The positions that each axis covers, fitted to the marks, and the values to mark along it.</summary>
internal sealed record FittedAxes(AxisRange X, AxisRange Y, Tick[] XTicks, Tick[] YTicks)
{
    /// <summary>The values to mark along the colour key of a heat map.</summary>
    public Tick[] HeightTicks { get; init; } = [];

    public static FittedAxes Of(Plot plot)
    {
        if (!plot.Axes) return WithoutTicks(plot);

        // limits are used exactly as given, with no padding
        var x = plot.XLimits is var (xMin, xMax)
            ? plot.XScale.Positions(xMin, xMax)
            : Fit(
                Values(plot.Marks.SelectMany(mark => mark.DrawnX)),
                Rectangles(plot).Select(mark => mark.X),
                plot.XScale);
        var y = plot.YLimits is var (yMin, yMax) ? plot.YScale.Positions(yMin, yMax) : FitHeights(plot);

        var xTicks = plot.PlaceNames is { } names ? NamedTicks(names, x) : plot.XScale.Ticks(x);
        var map = plot.Marks.OfType<HeatMap>().SingleOrDefault();

        return new FittedAxes(x, y, xTicks, plot.YScale.Ticks(y))
        {
            HeightTicks = map is null ? [] : TickGenerator.Between(map.Range),
        };
    }

    private static FittedAxes WithoutTicks(Plot plot)
    {
        var x = plot.XLimits is var (xMin, xMax)
            ? plot.XScale.Positions(xMin, xMax)
            : Ends(Values(plot.Marks.SelectMany(mark => mark.DrawnX)), plot.XScale);
        var y = plot.YLimits is var (yMin, yMax)
            ? plot.YScale.Positions(yMin, yMax)
            : Ends(Values(plot.Marks.SelectMany(mark => mark.DrawnY)), plot.YScale);

        // the margin is the same all round. A horizontal line has no height, so 4% of that would leave it none
        var longest = Math.Max(x.Width, y.Width);
        var margin = x.IsConstant && y.IsConstant ? 1 : 0.04 * longest;

        // doubles near 1e17 are 16 apart, so 1e17 + 1 is still 1e17, and a margin of 1 would be lost
        margin = Math.Max(margin, Math.Max(x.SmallestWidth, y.SmallestWidth));
        if (plot.XLimits is null) x = x.Widen(margin);
        if (plot.YLimits is null) y = y.Widen(margin);

        return new FittedAxes(x, y, [], []);

        static AxisRange Ends(double[] values, AxisScale scale) => scale.Positions(values.Min(), values.Max());
    }

    private static double[] Values(IEnumerable<double> drawn)
    {
        double[] values = [.. drawn];
        if (values.Length == 0)
            throw new InvalidOperationException("Add something to the plot, or set both limits, before drawing it");

        return values;
    }

    private static IEnumerable<RectangleMark> Rectangles(Plot plot) => plot.Marks.OfType<RectangleMark>();

    private static AxisRange Fit(double[] values, IEnumerable<AxisRange> edges, AxisScale scale)
    {
        // padding would leave an empty border around a heat map, contours or arrows
        // so stop at their edges if everything else lies inside them
        var ends = new AxisRange(values.Min(), values.Max());

        return edges.Contains(ends) ? scale.Positions(ends.Min, ends.Max) : scale.Covering(values);
    }

    private static AxisRange FitHeights(Plot plot)
    {
        var heights = Values(plot.Marks.SelectMany(mark => mark.DrawnY));
        var range = Fit(heights, Rectangles(plot).Select(mark => mark.Y), plot.YScale);

        // padding below 0 would leave a bar or another filled area floating above the axis
        var standsOnAxis = plot.Marks.Any(mark => mark.IsFilled) && heights.Min() == 0;

        return standsOnAxis ? range with { Min = 0 } : range;
    }

    private static Tick[] NamedTicks(string[] names, AxisRange range)
    {
        var ticks = names.Select((name, i) => new Tick(i, name));

        return [.. ticks.Where(tick => tick.Value >= range.Min && tick.Value <= range.Max)];
    }
}
