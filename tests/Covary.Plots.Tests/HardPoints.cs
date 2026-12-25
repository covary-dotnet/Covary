using Covary.Tests;
using QuickCheck;

namespace Covary.Plots.Tests;

/// <summary>
/// Points for a plot, from left to right, on axes that are linear or logarithmic. They can be far from 0 and close
/// together, or as small and as large as a plot takes. A height of null is a gap.
/// </summary>
internal sealed record HardPoints(Axis AxisX, Axis AxisY, int[] Steps, int?[] Heights)
{
    public static Generator<HardPoints> Draw { get; } =
        from x in Axis.Draw
        from y in Axis.Draw
        from length in Generate.Between(1, 12)
        from steps in Generate.Between(1, 9).Array(length, length)
        from first in Generate.Between(-9, 9)
        from others in Generate.Between(-9, 9).Nullable(0.1).Array(length - 1, length - 1)
        select new HardPoints(x, y, steps, [first, .. others]);

    public double[] X => [.. Steps.Select((_, i) => AxisX.At(Steps[..(i + 1)].Sum()))];

    public double[] Y => [.. Heights.Select(height => height is { } place ? AxisY.At(place) : double.NaN)];

    public Plot NewPlot() => new() { LogX = AxisX.IsLog, LogY = AxisY.IsLog };
}

/// <summary>The values of an axis at the whole numbers. On a log axis, seven of them make a power of ten.</summary>
internal sealed record Axis(bool IsLog, double Unit, double Start)
{
    public static Generator<Axis> Draw { get; } = Generate.Build(
        Generate.Frequency((2, Generate.Constant(false)), (1, Generate.Constant(true))),
        Generate.Frequency((4, HardNumbers.Unit), (1, Generate.Elements(1e-270, 1e270))),
        HardNumbers.Offset,
        (isLog, unit, start) => new Axis(isLog, unit, start));

    public double At(int place) => IsLog ? Unit * Math.Pow(10, place / 7.0) : Unit * (Start + place);
}
