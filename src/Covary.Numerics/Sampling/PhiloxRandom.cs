using System.Buffers.Binary;

namespace Covary.Numerics.Sampling;

/// <summary>
/// Random numbers that stay the same in every version and on every computer. For repeats of an experiment, give each a
/// stream of its own. The method is Philox4x64-10, by Salmon, Moraes, Dror and Shaw (2011).
/// </summary>
/// <remarks>
/// Not for several threads at once: give each a stream of its own. Not for secrets either: use
/// <see cref="System.Security.Cryptography.RandomNumberGenerator"/>.
/// <para>
/// With .NET's own <see cref="Random"/>, seeds in a row give related numbers: the average of the first numbers of 100
/// such seeds varies about a third as much as it should. Neither seeds nor streams in a row have this problem here.
/// </para>
/// <para>
/// Methods of Random that are not listed here, such as Shuffle and GetItems, are .NET's own and may change with it.
/// What a distribution makes of the numbers may change with the version of Covary, and with the computer, nearly always
/// only in its last digits.
/// </para>
/// </remarks>
public sealed class PhiloxRandom : Random
{
    // from the paper. The steps are the digits after the point of the golden ratio and of root(3), times 2^64
    private const ulong MultiplierA = 0xD2E7470EE14C6C93;
    private const ulong MultiplierC = 0xCA5A826395121157;
    private const ulong SeedStep = 0x9E3779B97F4A7C15;
    private const ulong StreamStep = 0xBB67AE8584CAA73B;

    private readonly ulong _seed;
    private readonly ulong _stream;

    // the random bits come in blocks of four times 64
    private readonly ulong[] _block = new ulong[4];
    private ulong _drawn;

    /// <param name="seed">Any number, also a negative one. Each has other random numbers.</param>
    /// <param name="stream">
    /// Each stream has other numbers. Left out, it is stream 0, so start the streams of repeats at 1.
    /// </param>
    public PhiloxRandom(long seed, long stream = 0)
    {
        // a negative number keeps its bits, so -1 becomes 2^64 - 1
        _seed = (ulong)seed;
        _stream = (ulong)stream;
    }

    /// <summary>From 0 up to, but not including, 1.</summary>
    public override double NextDouble()
    {
        // a double has 53 bits, so take the highest 53 and divide by 2^53
        return (NextBits() >> 11) * (1.0 / (1L << 53));
    }

    /// <inheritdoc cref="NextDouble"/>
    public override float NextSingle()
    {
        // a float has 24 bits. This is NextDouble cut off, and not rounded, which could give 1
        return (NextBits() >> 40) * (1f / (1 << 24));
    }

    /// <summary>From 0 up to, but not including, the largest int.</summary>
    public override int Next() => Next(int.MaxValue);

    /// <summary>From 0 up to, but not including, maxValue. Each is equally likely.</summary>
    public override int Next(int maxValue)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxValue);

        return (int)NextBelow((ulong)maxValue);
    }

    /// <summary>From minValue up to, but not including, maxValue. Each is equally likely.</summary>
    public override int Next(int minValue, int maxValue) => (int)NextInt64(minValue, maxValue);

    /// <summary>From 0 up to, but not including, the largest long.</summary>
    public override long NextInt64() => NextInt64(long.MaxValue);

    /// <inheritdoc cref="Next(int)"/>
    public override long NextInt64(long maxValue)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxValue);

        return (long)NextBelow((ulong)maxValue);
    }

    /// <inheritdoc cref="Next(int, int)"/>
    public override long NextInt64(long minValue, long maxValue)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(minValue, maxValue);

        // the difference can be too large for a long, but it fits a ulong. The casts and the sum wrap around at 2^64
        return minValue + (long)NextBelow((ulong)maxValue - (ulong)minValue);
    }

    /// <inheritdoc cref="NextBytes(Span{byte})"/>
    public override void NextBytes(byte[] buffer)
    {
        ArgumentNullException.ThrowIfNull(buffer);

        NextBytes(buffer.AsSpan());
    }

    /// <summary>
    /// Fills the buffer. Each call starts with 8 new bytes and drops those that it does not need, so two calls for 3
    /// bytes are not the same as one for 6.
    /// </summary>
    public override void NextBytes(Span<byte> buffer)
    {
        // the lowest byte first, on every processor
        Span<byte> eight = stackalloc byte[8];
        while (buffer.Length > 0)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(eight, NextBits());

            var count = Math.Min(8, buffer.Length);
            eight[..count].CopyTo(buffer);
            buffer = buffer[count..];
        }
    }

    // only for .NET itself. Every method that would call it is overridden here
    protected override double Sample() => NextDouble();

    /// <summary>A whole number below the count, each equally likely. It is 0 for a count of 0.</summary>
    private ulong NextBelow(ulong count)
    {
        // by Lemire (2019): 64 bits divided by 2^64 are a share from 0 to 1, and the answer is that share of the count
        // bits * count has 128 bits, and dividing by 2^64 leaves the higher 64. The lower 64 are the rest
        var answer = Math.BigMul(NextBits(), count, out var rest);

        // leftOver below is less than count, so most draws need no division
        if (rest >= count) return answer;

        // 2^64 numbers do not go evenly into 10 answers: 6 are left over. Without those whose rest is below 6, every
        // answer has the same number of them. So draw again below 2^64 mod count
        // that is (2^64 - count) mod count, and 0 - count wraps around to 2^64 - count
        var leftOver = (0 - count) % count;
        while (rest < leftOver)
        {
            answer = Math.BigMul(NextBits(), count, out rest);
        }

        return answer;
    }

    /// <summary>The next 64 random bits. Every method above starts from these, and none keeps some for later.</summary>
    private ulong NextBits()
    {
        var place = _drawn++;
        if (place % 4 == 0) FillBlock(place / 4 + 1);

        return _block[place % 4];
    }

    /// <summary>Encrypts the number of the block: 1, 2, 3 and so on, with the seed and the stream as the key.</summary>
    private void FillBlock(ulong number)
    {
        // a cipher turns a plain counter into bits that look random, and a new key gives others
        // the counter has 256 bits, in four words. Only the lowest is used, and the others are room for later
        var (a, b, c, d) = (number, 0UL, 0UL, 0UL);
        var (seed, stream) = (_seed, _stream);

        for (var round = 0; round < 10; round++)
        {
            // the higher 64 bits of a * multiplier depend on every bit of a, and the lower 64 still tell which a it was
            // so the higher go into the other pair by exclusive or, with the key, and the words change places
            var highA = Math.BigMul(MultiplierA, a, out var lowA);
            var highC = Math.BigMul(MultiplierC, c, out var lowC);
            (a, b, c, d) = (highC ^ b ^ seed, lowC, highA ^ d ^ stream, lowA);

            // a new key for each round, or all rounds would be the same. The sums wrap around at 2^64
            seed += SeedStep;
            stream += StreamStep;
        }

        (_block[0], _block[1], _block[2], _block[3]) = (a, b, c, d);
    }
}
