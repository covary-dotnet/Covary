namespace Covary.Plots;

/// <summary>
/// A colour, as amounts of red, green and blue from 0 to 255. The six with names go well together. A series without a
/// colour takes Blue, Rust, Green or Ink. Each of those is easy to read on white or cream, and any two of them look
/// different to a colour-blind reader.
/// </summary>
/// <remarks>
/// When a second line, set of points or area has to take the same one, it is drawn with dashes, rings or a dashed
/// outline. A third looks like the second, so with more than eight, give them colours of your own. Any colour is
/// allowed anywhere, so check that a pale one can be seen against what is behind it.
/// </remarks>
/// <param name="R">The amount of red, from 0 to 255.</param>
/// <param name="G">The amount of green, from 0 to 255.</param>
/// <param name="B">The amount of blue, from 0 to 255.</param>
public readonly record struct PlotColor(byte R, byte G, byte B)
{
    /// <summary>The first colour that a plot picks for a series without one.</summary>
    public static PlotColor Blue { get; } = new(47, 69, 184);

    /// <summary>The second colour that a plot picks for a series without one.</summary>
    public static PlotColor Rust { get; } = new(176, 76, 6);

    /// <summary>The third colour that a plot picks for a series without one.</summary>
    public static PlotColor Green { get; } = new(18, 128, 102);

    /// <summary>A very dark blue, for text, axes, and any shape or arrow that is not given a colour.</summary>
    public static PlotColor Ink { get; } = new(27, 33, 64);

    /// <summary>For text or an outline on top of a strong fill.</summary>
    public static PlotColor White { get; } = new(255, 255, 255);

    /// <summary>For the fill of a shape. It is too pale for a line, a dot or text on white.</summary>
    public static PlotColor Apricot { get; } = new(255, 208, 160);

    /// <summary>Reads a colour written as on a web page: # and two digits each for red, green and blue.</summary>
    public static PlotColor FromHex(string hex)
    {
        ArgumentNullException.ThrowIfNull(hex);
        if (hex.Length != 7 || hex[0] != '#')
            throw new ArgumentException($"'{hex}' must be # and six digits, such as #2f45b8", nameof(hex));

        var digits = hex[1..];
        foreach (var digit in digits)
        {
            if (!char.IsAsciiHexDigit(digit))
                throw new ArgumentException($"'{hex}' has a '{digit}', which is not 0 to 9 or a to f", nameof(hex));
        }

        // a pair of digits counts in sixteens, so 2f is 2 * 16 + 15 = 47
        var amounts = Convert.FromHexString(digits);

        return new PlotColor(amounts[0], amounts[1], amounts[2]);
    }

    /// <summary>Writes the colour in the form that FromHex reads, such as #2f45b8.</summary>
    public override string ToString() => $"#{R:x2}{G:x2}{B:x2}";
}
