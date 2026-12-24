using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

// heights over two inputs, x and y
public sealed partial class Plot
{
    /// <summary>
    /// Colours a rectangle by the height of a function of $x$ and $y$, from pale where it is low to dark where it is
    /// high. With axes, a key beside the plot gives the heights. Add it first, so that everything else is drawn on top.
    /// </summary>
    /// <remarks>
    /// The function is sampled once now, at 101 by 101 points that are evenly spaced along the axes and include the
    /// edges. NaN is not allowed. To zoom in, give a smaller rectangle instead of setting limits, so that the cells
    /// stay small. A plot can have one heat map.
    /// </remarks>
    public void HeatMap(Func<double, double, double> f, (double Min, double Max) x, (double Min, double Max) y)
    {
        if (_marks.OfType<HeatMap>().Any())
            throw new InvalidOperationException("The plot already has a heat map, and the key can only describe one");

        _marks.Add(new HeatMap(SampleHeights(f, x, y)));
    }

    /// <summary>
    /// Draws contours, the lines of equal height of a function of $x$ and $y$, each labelled where there is room. The
    /// heights are round numbers, and over a heat map of the same function they are the ones on its key. The very
    /// lowest and highest heights have no line.
    /// </summary>
    /// <remarks>Sampled in the same way as a heat map.</remarks>
    public void Contours(Func<double, double, double> f, (double Min, double Max) x, (double Min, double Max) y)
    {
        var grid = SampleHeights(f, x, y);
        if (grid.Range.IsConstant)
            throw new ArgumentException("The height never changes, so there are no contour lines", nameof(f));

        _marks.Add(new Contours(grid.X, grid.Y, MarchingSquares.Lines(grid)));
    }

    private HeightGrid SampleHeights(
        Func<double, double, double> f,
        (double Min, double Max) x,
        (double Min, double Max) y)
    {
        ArgumentNullException.ThrowIfNull(f);
        CheckLimits(x, XScale, nameof(x));
        CheckLimits(y, YScale, nameof(y));

        return new HeightGrid(f, new AxisRange(x.Min, x.Max), new AxisRange(y.Min, y.Max), XScale, YScale);
    }
}
