namespace Covary.Plots.Layout;

/// <summary>Works out how wide the bars of a chart are, and how many values fall in each bar of a histogram.</summary>
internal static class BarLayout
{
    /// <summary>The boxes of a box plot are 1 apart, so this leaves as much space as they take.</summary>
    public const double BoxWidth = 0.5;

    public static double SmallestGap(ReadOnlySpan<double> x)
    {
        // one bar has no neighbour to measure from. Most outcomes are whole numbers, which are 1 apart
        if (x.Length == 1) return 1;

        var smallest = double.PositiveInfinity;
        for (var i = 1; i < x.Length; i++) smallest = Math.Min(smallest, x[i] - x[i - 1]);

        return smallest;
    }

    /// <summary>The Rice rule, 2 * n^(1/3). 1000 values get 20 bins.</summary>
    public static int DefaultBinCount(int n)
    {
        // wide bins hide the shape. Narrow ones hold few values each, so their heights jump about by chance
        // more values allow narrower bins, but slowly: 8 times as many values give twice as many bins,
        // so each bin still holds 4 times as many and its height is steadier too
        return (int)Math.Round(2 * Math.Cbrt(n));
    }

    public static double[] CountInBins(ReadOnlySpan<double> values, AxisRange range, int bins)
    {
        var width = range.Width / bins;
        var tolerance = range.Tolerance(width);

        var counts = new double[bins];
        foreach (var value in values)
        {
            // the number of whole widths between the start and the value is the number of bins to its left
            var bin = (int)((value - range.Min + tolerance) / width);

            // every bin is to the left of the largest value, so bring it back into the last one
            counts[Math.Min(bin, bins - 1)]++;
        }

        return counts;
    }
}
