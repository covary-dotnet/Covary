using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots;

public sealed partial class Plot
{
    /// <summary>
    /// Draws a named box for each group of values, from its lower quartile to its upper quartile, with a line at the
    /// median. They stand at $x = 0, 1, 2$ and so on, as named bars do.
    /// </summary>
    /// <remarks>
    /// A whisker ends at the last value within 1.5 times the height of the box, and each value further out, an outlier,
    /// is a dot. The quartiles are the same as those of Quantile in Covary.Numerics, and of Matplotlib. For an even
    /// number of values, the box plots of R have slightly different ones, called hinges.
    /// </remarks>
    public void BoxPlot(
        ReadOnlySpan<string> names,
        ReadOnlySpan<double[]> groups,
        string? label = null,
        PlotColor? color = null)
    {
        RejectLog(LogX, "A box plot");
        if (names.IsEmpty) throw new ArgumentException("At least one group is required", nameof(names));

        CheckNames(names);
        if (groups.Length != names.Length)
            throw new ArgumentException($"Expected {names.Length} groups, but got {groups.Length}", nameof(groups));

        var x = new double[groups.Length];
        var boxes = new BoxSummary[groups.Length];
        for (var i = 0; i < groups.Length; i++)
        {
            CheckX(groups[i], YScale, $"{nameof(groups)}[{i}]");

            (x[i], boxes[i]) = (i, BoxSummary.Of(groups[i]));
        }

        var boxColor = color ?? LeastUsedColor();
        Add(
            SeriesKind.Boxes,
            x,
            [.. boxes.Select(box => box.LowerQuartile)],
            [.. boxes.Select(box => box.UpperQuartile)],
            label,
            boxColor,
            BarLayout.BoxWidth);
        _marks.Add(new BoxPlot(boxes, boxColor));
        PlaceNames = names.ToArray();
    }
}
