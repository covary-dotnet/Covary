using Covary.Plots.Layout;
using Covary.Plots.Marks;
using Covary.Plots.Rendering;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

/// <summary>A figure built from series and shapes, and drawn as SVG.</summary>
public sealed partial class Plot
{
    private static readonly PlotColor[] SeriesColors = [PlotColor.Blue, PlotColor.Rust, PlotColor.Green, PlotColor.Ink];

    private readonly List<IMark> _marks = [];

    /// <summary>Everything on the plot, in the order it was added. Later marks are drawn on top.</summary>
    internal IReadOnlyList<IMark> Marks => _marks;

    internal IReadOnlyList<Series> Series => [.. _marks.OfType<Series>()];

    /// <summary>The names of the places 0, 1, 2 and so on along the x axis, if its bars or boxes have them.</summary>
    internal string[]? PlaceNames { get; private set; }

    /// <summary>
    /// The title above the plot, or null for none. It is written smaller if it is long. One that is still too long is
    /// cut off, and so is a long label.
    /// </summary>
    public string? Title { get; set; }

    /// <summary>What the $x$ axis shows, such as "Time (s)", or null for no label.</summary>
    public string? XLabel { get; set; }

    /// <summary>What the $y$ axis shows, such as "Height (m)", or null for no label.</summary>
    public string? YLabel { get; set; }

    /// <summary>Joins the points in the order given. NaN in $y$ leaves a gap.</summary>
    public void Line(ReadOnlySpan<double> x, ReadOnlySpan<double> y, string? label = null, PlotColor? color = null)
    {
        CheckX(x, XScale);
        CheckHeights(y, YScale, x.Length, nameof(y));

        Add(SeriesKind.Line, x, y, y, label, color);
    }

    /// <summary>Draws a vertical line across the whole plot, such as one at the mean of some values.</summary>
    public void LineAtX(double x, string? label = null, PlotColor? color = null)
    {
        if (!XScale.CanHold(x)) throw OutOfRange(x, nameof(x), nameof(x), XScale);

        // the line has no ends of its own, so it never stretches the y axis
        double[] y = [double.NegativeInfinity, double.PositiveInfinity];
        Add(SeriesKind.Line, [x, x], y, y, label, color);
    }

    /// <summary>Draws a horizontal line across the whole plot.</summary>
    public void LineAtY(double y, string? label = null, PlotColor? color = null)
    {
        if (!YScale.CanHold(y)) throw OutOfRange(y, nameof(y), nameof(y), YScale);

        Add(SeriesKind.Line, [double.NegativeInfinity, double.PositiveInfinity], [y, y], [y, y], label, color);
    }

    /// <summary>Draws a dot at each point. A point with NaN in $y$ is skipped.</summary>
    public void Scatter(ReadOnlySpan<double> x, ReadOnlySpan<double> y, string? label = null, PlotColor? color = null)
    {
        CheckX(x, XScale);
        CheckHeights(y, YScale, x.Length, nameof(y));

        Add(SeriesKind.Scatter, x, y, y, label, color);
    }

    /// <summary>
    /// Shades between two curves. Needs increasing $x$. NaN in either curve leaves a gap. Later series are drawn on
    /// top, so add a band before the line it surrounds.
    /// </summary>
    public void FillBetween(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper,
        string? label = null,
        PlotColor? color = null)
    {
        CheckX(x, XScale);
        CheckHeights(lower, YScale, x.Length, nameof(lower));
        CheckHeights(upper, YScale, x.Length, nameof(upper));

        // the outline would cross itself if either order were broken
        CheckIncreasing(x);
        for (var i = 0; i < x.Length; i++)
        {
            if (lower[i] > upper[i])
                throw new ArgumentException($"lower[{i}] is {lower[i]}, but upper[{i}] is {upper[i]}", nameof(lower));
        }

        Add(SeriesKind.Band, x, lower, upper, label, color);
    }

    /// <summary>
    /// Draws a separate bar from 0 to each height, such as the probability of each outcome of a die. Needs increasing
    /// $x$. A bar with NaN for its height is skipped.
    /// </summary>
    public void Bars(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> heights,
        string? label = null,
        PlotColor? color = null)
    {
        RejectLog(LogX || LogY, "A bar");
        CheckX(x, XScale);
        CheckHeights(heights, YScale, x.Length, nameof(heights));
        CheckIncreasing(x);

        // a gap shows that nothing lies between two outcomes, and a fifth of the space is enough to see one
        Add(SeriesKind.Bars, x, new double[x.Length], heights, label, color, barWidth: 0.8 * BarLayout.SmallestGap(x));
    }

    /// <summary>
    /// Draws a named bar for each height, such as the probabilities of tails and heads. They stand at $x = 0, 1, 2$ and
    /// so on. Names that do not fit are left out. A second set stands in the same places, and is drawn over the first.
    /// </summary>
    public void Bars(
        ReadOnlySpan<string> names,
        ReadOnlySpan<double> heights,
        string? label = null,
        PlotColor? color = null)
    {
        CheckNames(names);

        var x = new double[names.Length];
        for (var i = 0; i < x.Length; i++) x[i] = i;

        Bars(x, heights, label, color);
        PlaceNames = names.ToArray();
    }

    /// <summary>
    /// Divides the range of the values into equal bins, and draws a bar for how many values fall in each.
    /// With density, the areas of the bars add up to 1, like the area under a probability density, so the two compare.
    /// Without a number of bins, $n$ values get $2 n^{1/3}$ by the Rice rule, or a single one if they are all equal.
    /// </summary>
    /// <remarks>
    /// A value on the edge between two bins, or within a billionth of a bin below it, goes in the one on its right, and
    /// the largest value in the last bin. With whole numbers such as dice rolls, count each outcome and use Bars,
    /// because equal bins can hold different numbers of them.
    /// </remarks>
    public void Histogram(
        ReadOnlySpan<double> values,
        int? bins = null,
        bool density = false,
        string? label = null,
        PlotColor? color = null)
    {
        RejectLog(LogX || LogY, "A histogram");
        CheckX(values, XScale, nameof(values));

        var all = values.ToArray();
        var range = new AxisRange(all.Min(), all.Max());
        var binCount = bins ?? (range.IsConstant ? 1 : BarLayout.DefaultBinCount(values.Length));
        ArgumentOutOfRangeException.ThrowIfLessThan(binCount, 1, nameof(bins));

        // equal values leave no width to divide, so the bins share some room around them
        if (range.IsConstant) range = XScale.Covering(all);

        var width = range.Width / binCount;
        var middles = new double[binCount];
        for (var i = 0; i < binCount; i++) middles[i] = range.Min + (i + 0.5) * width;

        var heights = BarLayout.CountInBins(values, range, binCount);
        if (density)
        {
            // a bar should have the area count / n, its share of the n values, because all the shares add up to 1
            // area = height * width, so height = count / (n * width)
            for (var i = 0; i < binCount; i++) heights[i] /= values.Length * width;
        }

        Add(SeriesKind.Bars, middles, new double[binCount], heights, label, color, barWidth: width);
    }

    /// <summary>
    /// Draws a function as a line through samples that are evenly spaced along the axis, taken once now.
    /// A change between two samples is missed, so raise samples for a curve that moves fast. Return NaN to leave a gap.
    /// </summary>
    public void Function(
        Func<double, double> f,
        double from,
        double to,
        int samples = 257,
        string? label = null,
        PlotColor? color = null)
    {
        var (x, y) = Sample(f, from, to, samples);

        Line(x, y, label, color);
    }

    /// <summary>
    /// Fills the area between a function and 0, in apricot unless it has a fill. Under a probability density, that is
    /// the probability of a value between from and to. A change between two samples is missed, so raise samples for a
    /// curve that moves fast. NaN is not allowed. Add it before the curve, so the curve is drawn on top.
    /// </summary>
    public void FillUnder(
        Func<double, double> f,
        double from,
        double to,
        int samples = 257,
        PlotColor? fill = null)
    {
        RejectLog(LogY, "The area down to 0");
        var (x, y) = Sample(f, from, to, samples);

        // up the left side, along the curve and down the right side. Closing the outline then runs back along 0
        Polygon([(from, 0), .. x.Zip(y), (to, 0)], fill ?? PlotColor.Apricot);
    }

    /// <summary>
    /// Draws the figure as an SVG document, with its size in pixels. The plot is not changed. With EqualScales, or
    /// without Axes, the figure is cut to fit, so it can be narrower or lower than this.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// There is nothing to draw and no limits. Or the figure is cut to fit, and that leaves under 24 pixels one way for
    /// the data, or under 2 without Axes.
    /// </exception>
    public string ToSvg(int width = 800, int height = 450) => PlotRenderer.Render(this, width, height);

    /// <summary>
    /// Saves the figure of <see cref="ToSvg"/> to a file, such as plot.svg, which a browser can open. A file that is
    /// already there is replaced.
    /// </summary>
    /// <exception cref="ArgumentException">The path does not end in .svg, which is the only format.</exception>
    public void Save(string path, int width = 800, int height = 450) =>
        SvgFile.Write(path, () => ToSvg(width, height));

    private void CheckNames(ReadOnlySpan<string> names)
    {
        if (DateX) throw new InvalidOperationException("Named places cannot be drawn on an axis of dates");
        if (PlaceNames is not null && !names.SequenceEqual(PlaceNames))
            throw new ArgumentException("The plot already has other names along x", nameof(names));
    }

    private Series Add(
        SeriesKind kind,
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper,
        string? label,
        PlotColor? color,
        double barWidth = 0)
    {
        var seriesColor = color ?? LeastUsedColor();

        // a colour that the caller chose is left as it is, because a match may be meant
        var dashed = color is null && Series.Any(s => s.Kind == kind && s.Color == seriesColor);
        var series = new Series(
            kind,
            x.ToArray(),
            lower.ToArray(),
            upper.ToArray(),
            label,
            seriesColor,
            barWidth,
            dashed);
        if (series.Runs().Count == 0) throw new ArgumentException("Every point has a NaN, so there is nothing to draw");

        _marks.Add(series);

        return series;
    }

    /// <summary>Picks the colour that the fewest series have. Ties go to the first in the palette.</summary>
    private PlotColor LeastUsedColor() =>
        SeriesColors.MinBy(color => Series.Count(s => s.Color == color));

    private (double[] X, double[] Y) Sample(
        Func<double, double> f,
        double from,
        double to,
        int samples)
    {
        ArgumentNullException.ThrowIfNull(f);
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 2);
        if (!XScale.CanHold(from)) throw OutOfRange(from, nameof(from), nameof(from), XScale);
        if (!XScale.CanHold(to)) throw OutOfRange(to, nameof(to), nameof(to), XScale);
        if (to <= from) throw new ArgumentException($"to is {to}, but must be more than {from}", nameof(to));

        var x = new double[samples];
        var y = new double[samples];
        for (var i = 0; i < samples; i++)
        {
            // this is exact at both ends, so sqrt(1 - x^2) on [-1, 1] is never asked for a point just outside
            x[i] = XScale.Between(from, to, i / (samples - 1.0));
            y[i] = f(x[i]);

            // log(0), 1 / 0 and exp(700) end up here
            if (!CanDraw(y[i], YScale)) throw OutOfRange(y[i], $"f({x[i]})", nameof(f), YScale);
        }

        return (x, y);
    }
}
