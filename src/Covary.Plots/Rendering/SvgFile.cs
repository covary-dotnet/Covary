namespace Covary.Plots.Rendering;

/// <summary>Writes pictures to files.</summary>
internal static class SvgFile
{
    public static void Write(string path, Func<string> draw)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        // a browser or a viewer goes by the ending, and could not open an SVG that is called plot.png
        if (!path.EndsWith(".svg", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException(
                $"The path is {path}, but a picture can only be saved as SVG, so it must end in .svg", nameof(path));

        File.WriteAllText(path, draw());
    }
}
