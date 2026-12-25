using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Interpolation;

/// <summary>Increasing places with gaps that can be a million times as wide as others, often far from 0.</summary>
internal static class UnevenPlaces
{
    private static Generator<double> Gap { get; } = Generate.Build(
        Generate.Between(1, 9),
        Generate.Frequency((3, Generate.Constant(0)), (1, Generate.Between(-20, 0))),
        (digit, power) => Math.ScaleB(digit, power));

    // at 9e6 a double still has a thousand steps in the narrowest gap
    private static Generator<double> Start { get; } =
        Generate.Frequency((1, Generate.Constant(0.0)), (1, HardNumbers.Positive(0, 6).Select(start => -start)),
            (1, HardNumbers.Positive(0, 6)));

    public static Generator<double[]> Draw(int fewest, int most) =>
        Generate.Build(Gap.Array(fewest - 1, most - 1), Start, HardNumbers.Unit, (gaps, start, unit) =>
        {
            var places = new List<double> { start };
            foreach (var gap in gaps) places.Add(places[^1] + gap);

            return places.Select(place => place * unit).ToArray();
        });

    /// <summary>The place that share of the way from a to b, and never outside them.</summary>
    public static double Between(double a, double b, double share) => Math.Clamp(a + share * (b - a), a, b);

    /// <summary>How many times as wide the widest gap is as the narrowest.</summary>
    public static double Unevenness(double[] places)
    {
        double[] gaps = [.. places.Skip(1).Zip(places, (next, place) => next - place)];
        return gaps.Max() / gaps.Min();
    }
}
