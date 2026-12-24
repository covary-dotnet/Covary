using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>
/// The medians, whiskers and outliers of a box plot. The boxes are a Series, which gives them their place in the
/// legend. Box i stands at x = i.
/// </summary>
internal sealed record BoxPlot(BoxSummary[] Boxes, PlotColor Color) : IMark
{
    // half a place on each side, or a box alone would fill the whole plot
    public IEnumerable<double> DrawnX => [-0.5, Boxes.Length - 0.5];

    public IEnumerable<double> DrawnY =>
        Boxes.SelectMany(box => box.Outliers.Append(box.LowerWhisker).Append(box.UpperWhisker));

    public bool IsFilled => false;
}

/// <summary>What a box plot shows of one group of values. A whisker is the value where it ends.</summary>
internal sealed record BoxSummary(
    double LowerWhisker,
    double LowerQuartile,
    double Median,
    double UpperQuartile,
    double UpperWhisker,
    double[] Outliers)
{
    public static BoxSummary Of(ReadOnlySpan<double> values)
    {
        var sorted = values.ToArray();
        Array.Sort(sorted);

        var lowerQuartile = Quantile(sorted, 0.25);
        var upperQuartile = Quantile(sorted, 0.75);

        // Tukey's rule: a value over 1.5 times the interquartile range away from the box is an outlier
        // in a normal population that is 7 values in 1,000
        // the furthest value is 2.5 * upper - 1.5 * lower, which adds up the rounding of both, so allow for it twice
        var box = new AxisRange(lowerQuartile, upperQuartile);
        var reach = 1.5 * box.Width + 2 * box.Tolerance(box.Width);
        var isNear = sorted.ToLookup(value => value >= lowerQuartile - reach && value <= upperQuartile + reach);

        // the last near value can be inside the box: 0, 0, 0, 100 has an upper quartile of 25, and 100 is an outlier
        // the whisker then has no length
        return new BoxSummary(
            Math.Min(isNear[true].First(), lowerQuartile),
            lowerQuartile,
            Quantile(sorted, 0.5),
            upperQuartile,
            Math.Max(isNear[true].Last(), upperQuartile),
            [.. isNear[false]]);
    }

    /// <summary>The value a fraction of the way through sorted values, on a straight line between neighbours.</summary>
    private static double Quantile(double[] sorted, double fraction)
    {
        // n values have n - 1 gaps between them. For 10, 20, 30, 40 and 0.25, go 0.75 of the way from 10 to 20: 17.5
        var position = fraction * (sorted.Length - 1);
        var index = (int)position;
        var next = Math.Min(index + 1, sorted.Length - 1);

        return sorted[index] + (position - index) * (sorted[next] - sorted[index]);
    }
}
