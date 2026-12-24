namespace Covary.Numerics.Tests;

/// <summary>
/// Units to write the same problem in, such as millimetres and kilometres. The answer has to change with them, and
/// nothing else may.
/// </summary>
internal static class UnitSizes
{
    public static double[] Units { get; } = [1e-6, 1, 1e6];

    /// <summary>Every unit of x with every unit of f(x).</summary>
    public static (double Width, double Height)[] UnitPairs { get; } =
        [.. Units.SelectMany(width => Units.Select(height => (width, height)))];
}
