using Covary.Plots.Rendering;

namespace Covary.Plots;

/// <summary>
/// Several plots in one picture, given row by row: <c>new Figure([a, b], [c])</c> puts c below a and b, as wide as both
/// together. Their frames line up, although their labels have different widths.
/// </summary>
/// <remarks>
/// Each plot keeps its own axes, so give plots the same limits to compare them. A plot with EqualScales is cut to its
/// shape, and goes in the middle of its place. A plot without axes fills the space of a frame.
/// </remarks>
public sealed class Figure
{
    /// <param name="rows">The plots of each row, from the top down.</param>
    public Figure(params Plot[][] rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        if (rows.Length == 0) throw new ArgumentException("At least one row is required", nameof(rows));

        for (var i = 0; i < rows.Length; i++)
        {
            if (rows[i] is not { Length: > 0 } || rows[i].Contains(null))
                throw new ArgumentException($"rows[{i}] must have at least one plot, and no null",
                    nameof(rows));
        }

        Rows = [.. rows.Select(row => row.ToArray())];
    }

    /// <summary>The plots, row by row.</summary>
    public IReadOnlyList<IReadOnlyList<Plot>> Rows { get; }

    /// <summary>A title above all the plots, which have their own as well.</summary>
    public string? Title { get; set; }

    /// <summary>
    /// Draws the plots as one SVG document, with its size in pixels. The height is 300 for each row unless it is given.
    /// </summary>
    public string ToSvg(int width = 800, int? height = null) =>
        FigureRenderer.Render(this, width, height ?? 300 * Rows.Count);

    /// <summary>
    /// Saves the picture of <see cref="ToSvg"/> to a file, such as figure.svg, which a browser can open. A file that is
    /// already there is replaced.
    /// </summary>
    /// <inheritdoc cref="Plot.Save" path="/exception" />
    public void Save(string path, int width = 800, int? height = null) =>
        SvgFile.Write(path, () => ToSvg(width, height));
}
