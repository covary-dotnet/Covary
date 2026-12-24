using Covary.Plots.Layout;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

// the axes, and where each value goes along them
public sealed partial class Plot
{
    /// <summary>
    /// False draws only what you add, without axes, labels or a background. $x$ and $y$ then share one scale, so a
    /// circle is round, and the figure is cut to fit. Title is not drawn, but screen readers still read it out.
    /// </summary>
    public bool Axes { get; set; } = true;

    /// <summary>
    /// True makes one unit of $x$ as long on the page as one unit of $y$, so a circle is round and a right angle looks
    /// like one. The figure is cut to fit. Without axes this is always so. On a log axis, one unit is a power of ten.
    /// </summary>
    public bool EqualScales { get; set; }

    /// <summary>
    /// True gives $x$ a logarithmic scale, where each power of ten is equally long, so every $x$ must be above 0. It
    /// can only be set as the plot is made, because Function spaces its samples to match.
    /// </summary>
    /// <remarks>
    /// With LogY as well, a power law $y = ax^p$ is a straight line with slope $p$. Bars, histograms, circles and
    /// fields of arrows need linear axes, and FillUnder needs a linear $y$.
    /// </remarks>
    public bool LogX { get; init { field = value; CheckLimits(XLimits, XScale, nameof(XLimits)); } }

    /// <summary>
    /// True gives $y$ a logarithmic scale, in the same way as LogX. A height of 0 or below is then an error, and NaN
    /// still leaves a gap. With this one alone, an exponential $y = ab^x$ is a straight line.
    /// </summary>
    public bool LogY { get; init { field = value; CheckLimits(YLimits, YScale, nameof(YLimits)); } }

    /// <summary>
    /// True labels the $x$ axis with dates and times. Every $x$ is then a date as <see cref="ToX(DateTime)"/> gives it.
    /// It can only be set as the plot is made, because each $x$ is checked when it is added.
    /// </summary>
    /// <remarks>Named bars and box plots have places of their own, so they need another plot.</remarks>
    public bool DateX { get; init { field = value; CheckLimits(XLimits, XScale, nameof(XLimits)); } }

    /// <summary>
    /// Fixes the ends of the $x$ axis, and hides whatever is outside. Null fits the axis to the data. Unless YLimits is
    /// set, the $y$ axis still fits all the data, hidden or not.
    /// </summary>
    public (double Min, double Max)? XLimits { get; set => field = CheckLimits(value, XScale); }

    /// <summary>
    /// Fixes the ends of the $y$ axis, and hides whatever is outside. Null fits the axis to the data.
    /// </summary>
    public (double Min, double Max)? YLimits { get; set => field = CheckLimits(value, YScale); }

    internal AxisScale XScale => (LogX, DateX) switch
    {
        (true, true) => throw new InvalidOperationException("The x axis cannot be logarithmic and have dates as well"),
        (true, false) => AxisScale.Log,
        (false, true) => AxisScale.Date,
        _ => AxisScale.Linear,
    };

    internal AxisScale YScale => LogY ? AxisScale.Log : AxisScale.Linear;

    /// <summary>
    /// The place of a date on the $x$ axis of a plot with DateX. It is the number of days since the start of the year
    /// 1, so an hour is $1 / 24$.
    /// </summary>
    /// <remarks>
    /// The axis shows the date and time as they are written here, and looks at no time zone. For a DateTimeOffset, pass
    /// its UtcDateTime, or its DateTime for the clock where it was made. Where the clocks change, local time skips an
    /// hour in spring and repeats one in autumn, so draw measurements across a change in UTC.
    /// </remarks>
    public static double ToX(DateTime date) => DateScale.Days(date);

    /// <summary>The place of the start of a day on the $x$ axis of a plot with DateX.</summary>
    public static double ToX(DateOnly date) => date.DayNumber;

    private static void RejectLog(bool isLog, string mark)
    {
        if (isLog)
            throw new InvalidOperationException(
                $"{mark} cannot be drawn on a log axis, which has no 0 and where equal steps are not equally long");
    }
}
