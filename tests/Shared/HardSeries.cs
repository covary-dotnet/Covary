using QuickCheck;

namespace Covary.Tests;

/// <summary>
/// A series of values, one after the other: a level, a trend, a wave that comes back after each Period, a jump, and
/// noise. Each of them is often 0, also all at once, and the level can be 1e10 times the rest.
/// </summary>
internal sealed record HardSeries(
    double Unit, double Level, int Trend, int Wave, int Period, int Jump, int JumpAt, int[] Noise)
{
    /// <summary>
    /// One in six has 50 values or more, up to the 100 that QuickCheck prints of a list. Both ranges of the length
    /// begin at the shortest, so that a long series can shrink all the way.
    /// </summary>
    public static Generator<HardSeries> Draw(int shortest) =>
        from unit in HardNumbers.Unit
        from level in HardNumbers.Offset
        from trend in OftenZero(3)
        from wave in OftenZero(9)
        from period in Generate.Between(3, 12)
        from jump in OftenZero(50)
        from jumpAt in Generate.Between(1, 40)
        from mostNoise in Generate.Elements(0, 9)
        from length in Generate.Frequency((2, Generate.Between(shortest, 20)), (1, Generate.Between(shortest, 100)))
        from noise in Generate.Between(-mostNoise, mostNoise).Array(length, length)
        select new HardSeries(unit, level, trend, wave, period, jump, jumpAt, noise);

    public double[] Values() => [.. Noise.Select((noise, i) => Unit * (
        Level + Trend * i + Wave * Math.Sin(2 * Math.PI * i / Period) + (i >= JumpAt ? Jump : 0) + noise))];

    private static Generator<int> OftenZero(int most) =>
        Generate.Frequency((1, Generate.Constant(0)), (2, Generate.Between(-most, most)));
}
