using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

/// <summary>
/// A signal that can be longer than the 100 values that QuickCheck prints, so its samples come from a seed. One in Rare
/// of them is not 0, which makes it anything from a single click to noise. A level of 1e8 can hide it.
/// </summary>
internal sealed record HardSignal(int Length, int Seed, int Rare, double Level)
{
    // the transform takes another way for a prime above 175, and for a multiple of one
    private static readonly int[] AwkwardLengths = [179, 181, 257, 358, 509, 537];

    public static Generator<HardSignal> Draw { get; } = Generate.Build(
        Generate.Frequency(
            (2, Generate.Between(1, 20)),
            (2, Generate.Between(1, 400)),
            (1, Generate.Elements(AwkwardLengths)),
            (1, Generate.Elements(256, 512))),
        Generate.Between(0, 1_000_000),
        Generate.Elements(1, 5, 100),
        Generate.Elements(0, 1, 1e8),
        (length, seed, rare, level) => new HardSignal(length, seed, rare, level));

    /// <summary>A power of 2. At 2^600 a square is too large for a double, and at 2^-600 it is 0.</summary>
    public static Generator<int> Scale { get; } = Generate.Frequency(
        (1, Generate.Constant(0)), (1, Generate.Between(-20, 20)), (1, Generate.Elements(-600, 600)));

    public double[] Values()
    {
        var random = new Random(Seed);
        return [.. Enumerable.Range(0, Length).Select(_ =>
            Level + (random.Next(Rare) == 0 ? 2 * random.NextDouble() - 1 : 0))];
    }
}
