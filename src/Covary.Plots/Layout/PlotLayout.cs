using Covary.Plots.Marks;

namespace Covary.Plots.Layout;

/// <summary>Divides the space of one plot between the data and the text around it.</summary>
internal sealed record PlotLayout(double Width, double Height, PlotArea Area, Tick[] XTicks, Tick[] YTicks)
{
    public const double FontSize = 12;
    public const double TickLabelGap = 8;
    public const double TitleHeight = 40;
    public const double LegendRowHeight = 18;
    public const double LegendTextIndent = 20;
    public const double TitleMargins = 40;
    public const double ColorKeyWidth = 14;

    /// <summary>Any smaller and the data has less room than two lines of text.</summary>
    public const double SmallestSide = 24;

    /// <summary>
    /// Without axes no text needs room, so a figure can be as thin as a line, which is 2 pixels wide. Any thinner and
    /// not even that can be seen.
    /// </summary>
    private const double ThinnestFigure = 2;

    private const double TickLabelHeight = 16;
    private const double SmallestTitleSize = 11;
    private const double LargestTitleSize = 16;

    /// <summary>Only a plot with axes and a heat map has one.</summary>
    public ColorKey? ColorKey { get; init; }

    /// <summary>The ticks with something to write below their labels, such as the year that starts there.</summary>
    public Tick[] XGroups { get; init; } = [];

    public double TitleSize { get; init; } = LargestTitleSize;

    /// <summary>How far across the plot the middle of the x label is.</summary>
    public double XLabelMiddle { get; init; } = Area.Left + Area.Width / 2;

    /// <summary>How far down the plot the middle of the y label is.</summary>
    public double YLabelMiddle { get; init; } = Area.Top + Area.Height / 2;

    public static PlotLayout Create(Plot plot, int width, int height)
    {
        var axes = FittedAxes.Of(plot);

        return Create(plot, axes, Margins.Around(plot, axes), width, height);
    }

    /// <summary>The margins can be wider than this plot needs. One without axes has none.</summary>
    public static PlotLayout Create(Plot plot, FittedAxes axes, Margins margins, double width, double height)
    {
        if (!plot.Axes) return WithoutAxes(plot, axes, width, height);

        var areaWidth = width - margins.Left - margins.Right;
        var areaHeight = height - margins.Top - margins.Bottom;
        if (areaWidth < SmallestSide)
            throw new ArgumentException($"A width of {width} leaves no room for the data", nameof(width));
        if (areaHeight < SmallestSide)
            throw new ArgumentException($"A height of {height} leaves no room for the data", nameof(height));

        var area = new PlotArea(margins.Left, margins.Top, areaWidth, areaHeight, axes.X, axes.Y)
        {
            XScale = plot.XScale,
            YScale = plot.YScale,
        };
        var layout = new PlotLayout(width, height, area, axes.XTicks, axes.YTicks);
        if (plot.Marks.OfType<HeatMap>().SingleOrDefault() is { } map)
        {
            var keyArea = area with
            {
                Left = area.Right + Margins.BesideData(axes),
                Width = ColorKeyWidth,
                Y = map.Range,
                YScale = AxisScale.Linear,
            };
            layout = layout with { ColorKey = new ColorKey(keyArea, axes.HeightTicks) };
        }

        if (plot.EqualScales) layout = WithEqualScales(layout, plot);

        // fewer dates need a longer step, because every second Monday or third month could start anywhere
        var xTicks = plot.DateX ? DateTicks.Between(axes.X, layout.Area.Width) : axes.XTicks;
        xTicks = SpreadOut(xTicks, layout.Area.MapX, WidestLabel(xTicks) + TickLabelGap);

        layout = layout with
        {
            XTicks = xTicks,
            XGroups = FitGroups(xTicks, layout.Area),
            TitleSize = FitTitle(plot.Title ?? "", layout.Width),
        };

        return layout.SpreadUpwards();
    }

    private static Tick[] FitGroups(Tick[] xTicks, PlotArea area)
    {
        var groups = DateTicks.WithNewGroup(xTicks);
        if (groups.Length < 2) return groups;

        // the first can be close to the next, as 23:00 is to midnight. The next one shows which day came before it
        var gap = area.MapX(groups[1].Value) - area.MapX(groups[0].Value);

        return gap < WidestGroup(groups) + TickLabelGap ? groups[1..] : groups;
    }

    /// <summary>Shrinks the data one way until x and y have the same scale, and cuts the plot to fit.</summary>
    private static PlotLayout WithEqualScales(PlotLayout layout, Plot plot)
    {
        var before = layout.Area;
        var (width, height) = FitShape(before.X, before.Y, before.Width, before.Height);
        if (Math.Min(width, height) < SmallestSide)
            throw new InvalidOperationException(
                $"With equal scales, {before.X.Width} across and {before.Y.Width} up leave under {SmallestSide} " +
                "pixels one way. Draw it larger, or set limits");

        var area = before with { Width = width, Height = height };
        var (cutWidth, cutHeight) = (before.Width - width, before.Height - height);

        // the text around the data keeps the room it needs
        var plotWidth = Math.Max(layout.Width - cutWidth, Math.Min(layout.Width, TextWidth(plot, area.Left)));
        var plotHeight = Math.Max(layout.Height - cutHeight, Math.Min(layout.Height, LabelLength(plot.YLabel)));

        return layout with
        {
            Width = Math.Round(plotWidth),
            Height = Math.Round(plotHeight),
            Area = area,
            XLabelMiddle = KeepInside(area.Left + area.Width / 2, LabelLength(plot.XLabel), plotWidth),
            YLabelMiddle = KeepInside(area.Top + area.Height / 2, LabelLength(plot.YLabel), plotHeight),
            ColorKey = layout.ColorKey is { } key
                ? key with { Area = key.Area with { Left = key.Area.Left - cutWidth, Height = height } }
                : null,
        };
    }

    /// <summary>Leaves out labels beside the axis and the colour key where the area is too low for every one.</summary>
    private PlotLayout SpreadUpwards() => this with
    {
        YTicks = SpreadOut(YTicks, Area.MapY, TickLabelHeight),
        ColorKey = ColorKey is { } key
            ? key with { Ticks = SpreadOut(key.Ticks, key.Area.MapY, TickLabelHeight) }
            : null,
    };

    private static PlotLayout WithoutAxes(Plot plot, FittedAxes axes, double width, double height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);

        var (areaWidth, areaHeight) = FitShape(axes.X, axes.Y, width, height);
        var area = new PlotArea(0, 0, areaWidth, areaHeight, axes.X, axes.Y)
        {
            XScale = plot.XScale,
            YScale = plot.YScale,
        };

        var (roundedWidth, roundedHeight) = (Math.Round(area.Width), Math.Round(area.Height));
        if (Math.Min(roundedWidth, roundedHeight) < ThinnestFigure)
            throw new InvalidOperationException(
                $"Without axes, x and y have equal scales, and {axes.X.Width} across and {axes.Y.Width} up leave " +
                $"under {ThinnestFigure} pixels one way. Draw it larger, or set limits");

        return new PlotLayout(roundedWidth, roundedHeight, area, [], []);
    }

    /// <summary>Finds the largest size where one unit is as long up the page as across it.</summary>
    private static (double Width, double Height) FitShape(AxisRange x, AxisRange y, double width, double height)
    {
        // the scale is how many pixels one unit gets. The smaller of the two fits in both directions
        var scale = Math.Min(width / x.Width, height / y.Width);

        return (scale * x.Width, scale * y.Width);
    }

    /// <summary>The width that the title, the x label and the legend need.</summary>
    private static double TextWidth(Plot plot, double left)
    {
        var title = TitleMargins + EstimateWidth(plot.Title ?? "", SmallestTitleSize);
        var labels = plot.Series.Select(series => EstimateWidth(series.Label ?? "", FontSize));

        return labels.Select(label => left + LegendTextIndent + label)
            .Append(title)
            .Append(LabelLength(plot.XLabel))
            .Max();
    }

    private static double LabelLength(string? label) => TitleMargins + EstimateWidth(label ?? "", FontSize);

    /// <summary>Moves the middle of a label until neither end is past the side of the plot.</summary>
    private static double KeepInside(double middle, double length, double side)
    {
        // a label longer than the side goes in the centre
        var half = Math.Min(length, side) / 2;

        return Math.Clamp(middle, half, side - half);
    }

    /// <summary>Guesses how wide some text will be, in pixels.</summary>
    public static double EstimateWidth(string text, double fontSize)
    {
        // the true width depends on the font, which is only chosen when the picture is opened
        // in common fonts digits are 0.5 to 0.6 of the font size and average lower case text is about 0.5
        // so 0.6 usually leaves a little spare room. A line of capitals can still be wider than this
        return 0.6 * fontSize * text.Length;
    }

    /// <summary>Shrinks a long title until it fits, but stops while it is still readable.</summary>
    public static double FitTitle(string title, double width, double largest = LargestTitleSize)
    {
        // width grows in proportion to font size, so scale the size by room / width at the largest size
        var size = largest * (width - TitleMargins) / EstimateWidth(title, largest);

        return Math.Clamp(size, SmallestTitleSize, largest);
    }

    /// <summary>Keeps every tick if their labels fit, or else every second, every third and so on.</summary>
    private static Tick[] SpreadOut(Tick[] ticks, Func<double, double> toPixel, double labelSpace)
    {
        if (ticks.Length < 2) return ticks;

        Tick[] major = [.. ticks.Where(tick => !tick.IsMinor)];
        if (SmallestGap() < labelSpace && major.Length > 1) ticks = major;

        // drop ticks instead of taking a larger step, because the jump from 2 to 5 would often leave fewer labels
        var every = (int)Math.Ceiling(labelSpace / SmallestGap());

        // start from 0 where there is one, or else from the first power of ten, so that it keeps its label
        var start = Math.Max(
            Array.FindIndex(ticks, tick => tick.Value == 0),
            Array.FindIndex(ticks, tick => !tick.IsMinor));

        return [.. ticks.Where((_, i) => (i - start) % every == 0)];

        double SmallestGap() =>
            ticks.Zip(ticks.Skip(1), (a, b) => Math.Abs(toPixel(b.Value) - toPixel(a.Value))).Min();
    }

    public static double WidestLabel(Tick[] ticks) =>
        ticks.Select(tick => EstimateWidth(tick.Label, FontSize)).DefaultIfEmpty().Max();

    public static double WidestGroup(Tick[] ticks) =>
        ticks.Select(tick => EstimateWidth(tick.Group, FontSize)).DefaultIfEmpty().Max();
}
