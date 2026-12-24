namespace Covary.Plots.Marks;

internal enum SeriesKind { Line, Scatter, ErrorBars, Band, Bars, Boxes }

/// <summary>
/// One set of points on a plot. It owns its arrays. All but bands, bars and boxes have equal lower and upper heights.
/// ErrorBars are only the dots, as their bars are a mark of their own, and so are the whiskers of Boxes. Bars have a
/// lower height of 0. They and Boxes are the only kinds with a width, and X is the middle of each one. A line across
/// the whole plot runs from minus infinity to infinity. Dashed tells it from an earlier one of its kind and colour.
/// </summary>
internal sealed record Series(
    SeriesKind Kind,
    double[] X,
    double[] Lower,
    double[] Upper,
    string? Label,
    PlotColor Color,
    double BarWidth,
    bool Dashed) : IMark
{
    /// <summary>The values the x axis must have room for. An infinite end needs none.</summary>
    public IEnumerable<double> DrawnX => Runs().SelectMany(run => X[run]).SelectMany(Sides).Where(double.IsFinite);

    public IEnumerable<double> DrawnY => Runs().SelectMany(run => Lower[run].Concat(Upper[run])).Where(double.IsFinite);

    public bool IsFilled => Kind == SeriesKind.Bars;

    /// <summary>Finds the unbroken stretches between gaps. Heights of [1, 2, NaN, 3] give 0..2 and 3..4.</summary>
    public List<Range> Runs()
    {
        var runs = new List<Range>();
        var start = 0;

        for (var i = 0; i <= X.Length; i++)
        {
            // the end of the data closes the last run, just as a gap would
            if (i < X.Length && !IsGap(i)) continue;

            if (i > start) runs.Add(start..i);
            start = i + 1;
        }

        return runs;
    }

    private double[] Sides(double x) => [x - BarWidth / 2, x + BarWidth / 2];

    private bool IsGap(int i) => double.IsNaN(Lower[i]) || double.IsNaN(Upper[i]);
}
