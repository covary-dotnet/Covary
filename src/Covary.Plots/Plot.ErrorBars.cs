using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

// points with an interval around them
public sealed partial class Plot
{
    /// <summary>
    /// Draws a dot at each point with an error bar from $y - m$ to $y + m$ for a margin $m$, such as one standard error
    /// each way.
    /// </summary>
    /// <remarks>
    /// Horizontal bars go from $x - m$ to $x + m$. A point with NaN in $y$ is skipped, and one with NaN for its margin
    /// has no bar.
    /// </remarks>
    public void ErrorBars(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> margins,
        string? label = null,
        PlotColor? color = null,
        bool horizontal = false)
    {
        CheckX(x, XScale);
        CheckHeights(y, YScale, x.Length, nameof(y));
        CheckHeights(margins, AxisScale.Linear, x.Length, nameof(margins));

        var middle = horizontal ? x : y;
        var scale = horizontal ? XScale : YScale;
        var lower = new double[x.Length];
        var upper = new double[x.Length];
        for (var i = 0; i < x.Length; i++)
        {
            if (margins[i] < 0)
                throw new ArgumentException($"margins[{i}] is {margins[i]}, but must be at least 0", nameof(margins));

            (lower[i], upper[i]) = (middle[i] - margins[i], middle[i] + margins[i]);
            if (!CanDraw(lower[i], scale))
                throw OutOfRange(lower[i], $"{(horizontal ? "x" : "y")}[{i}] - margins[{i}]", nameof(margins), scale);
        }

        ErrorBars(x, y, lower, upper, label, color, horizontal);
    }

    /// <summary>
    /// Draws a dot at each point with an error bar from lower to upper, such as the ends of a confidence interval. They
    /// are values of $y$, or of $x$ for horizontal bars, and not distances from the point.
    /// </summary>
    /// <remarks>
    /// A point with NaN in $y$ is skipped, and one with NaN for either end has no bar. For bars both ways, add the
    /// points twice in one colour.
    /// </remarks>
    public void ErrorBars(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper,
        string? label = null,
        PlotColor? color = null,
        bool horizontal = false)
    {
        var scale = horizontal ? XScale : YScale;
        CheckX(x, XScale);
        CheckHeights(y, YScale, x.Length, nameof(y));
        CheckHeights(lower, scale, x.Length, nameof(lower));
        CheckHeights(upper, scale, x.Length, nameof(upper));

        var middle = horizontal ? x : y;
        var intervals = new List<((double X, double Y) Lower, (double X, double Y) Upper)>();
        for (var i = 0; i < x.Length; i++)
        {
            // this also catches the distances from the point, given by mistake in place of the ends
            if (lower[i] > middle[i] || upper[i] < middle[i])
                throw new ArgumentException(
                    $"lower[{i}] is {lower[i]} and upper[{i}] is {upper[i]}, but {middle[i]} must be between them",
                    nameof(lower));

            if (double.IsNaN(y[i] + lower[i] + upper[i])) continue;

            intervals.Add(horizontal ? ((lower[i], y[i]), (upper[i], y[i])) : ((x[i], lower[i]), (x[i], upper[i])));
        }

        var pointColor = color ?? LeastUsedColor();
        Add(SeriesKind.ErrorBars, x, y, y, label, pointColor);
        _marks.Add(new ErrorBars([.. intervals], pointColor, horizontal));
    }
}
