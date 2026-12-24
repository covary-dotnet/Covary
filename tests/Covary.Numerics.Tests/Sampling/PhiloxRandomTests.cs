using System.Buffers.Binary;
using System.Reflection;
using Covary.Numerics.Sampling;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// The numbers in the first part may never change, whatever the reason. People have written them into papers and tests.
/// If one of these tests fails, the code is wrong, and not the test. A better generator is a new class.
/// </summary>
/// <remarks>
/// NumPy 2.5.1 gives those marked with a call from np.random.Generator(np.random.Philox(key=1)). The others were worked
/// out in Python from its raw numbers, by the rule in the comment.
/// </remarks>
public class PhiloxRandomTests
{
    [Theory]
    [InlineData(0, 0, 213000021201967259, 4455796210202625458, 2055444239878205049)]
    [InlineData(1, 0, 5599841837815857887, 15655913098571550255, 2880178291573394738)]
    [InlineData(42, 3, 13138034844547723835, 1300617538256654245, 7267606706469440352)]
    [InlineData(-1, 0, 4333907348786404347, 13232047798055274199, 7584883013141392260)]
    [InlineData(1, -1, 10046448305440815242, 16593019674877866774, 11852581171639355692)]
    [InlineData(long.MinValue, long.MaxValue, 5888913217619929939, 11158373798029028070, 2028104593770176399)]
    [InlineData(long.MaxValue, long.MinValue, 14890155944611412985, 13720344855532195180, 1213926680162508990)]
    public void Bits_ForASeedAndAStream_NeverChange(long seed, long stream, ulong first, ulong second, ulong third)
    {
        // np.random.Philox(key=np.array([seed % 2**64, stream % 2**64], dtype=np.uint64)).random_raw(3)
        var random = new PhiloxRandom(seed, stream);

        Assert.Equal([first, second, third], Draw(3, () => Bits(random)));
    }

    [Fact]
    public void Bits_WhenABlockIsUsedUp_NeverChange()
    {
        // random_raw(6). A block has four
        var random = new PhiloxRandom(1);

        Assert.Equal(
            [
                5599841837815857887, 15655913098571550255, 2880178291573394738, 573812481542357666,
                16607021752199172844, 960460491066566553,
            ],
            Draw(6, () => Bits(random)));
    }

    [Fact]
    public void NextDoubleAndNextSingle_ForASeed_NeverChange()
    {
        // random(4)
        var doubles = new PhiloxRandom(1);
        Assert.Equal(
            [0.3035680343067586, 0.8487087496857769, 0.1561347780434731, 0.031106436954376093],
            Draw(4, doubles.NextDouble));

        // bits >> 40, divided by 2^24
        var floats = new PhiloxRandom(1);
        Assert.Equal([0.303568f, 0.84870875f, 0.15613472f, 0.031106412f], Draw(4, floats.NextSingle));
    }

    [Fact]
    public void NextAndNextInt64_ForASeed_NeverChange()
    {
        // bits * count >> 64, and plus the smallest
        AssertDraws([651907389, 1822588161, 335296882, 66800564, 1933311780], random => random.Next());
        Assert.Equal(1139966821, new PhiloxRandom(1, stream: 44488349).Next()); // from NextDouble it would be 1 less
        AssertDraws([30, 84, 15, 3], random => random.Next(100));
        AssertDraws([-2, 4, -4, -5], random => random.Next(-5, 6));
        AssertDraws(
            [-843668869, 1497692674, -1476889883, -2013882519], random => random.Next(int.MinValue, int.MaxValue));

        // integers(0, 2**63 - 1, 4), integers(0, 10**12, 4) and integers(-2**63, 2**63 - 1, 4)
        AssertDraws(
            [2799920918907928943, 7827956549285775126, 1440089145786697368, 286906240771178832],
            random => random.NextInt64());
        AssertDraws(
            [303568034306, 848708749685, 156134778043, 31106436954], random => random.NextInt64(1_000_000_000_000));
        AssertDraws(
            [-3623530199038917922, 6432541061716774446, -6343193745281381071, -8649559555312418143],
            random => random.NextInt64(long.MinValue, long.MaxValue));
    }

    [Fact]
    public void NextInt64_WhenSomeAreDrawnAgain_NeverChanges()
    {
        // integers(-2**63, 2, 4). 2^64 is nearly twice this count, and nearly half of the draws are left out
        var random = new PhiloxRandom(1);
        Assert.Equal(
            [-919861160755189385, -8743141791321492532, -6951968623762403426, -7665024833978856339],
            Draw(4, () => random.NextInt64(long.MinValue, 2)));
        Assert.Equal(4829305644157075203UL, Bits(random));

        // integers(-2**63, 0, 4). 2^64 is twice this count, so none is left over, also where the rest is 0
        AssertDraws(
            [-6423451117946846865, -1395415487569000681, -7783282891068078439, -8936465796083596975],
            random => random.NextInt64(long.MinValue, 0));
    }

    [Fact]
    public void Next_WhenOnlyOneNumberIsPossible_StillTakesOne()
    {
        var random = new PhiloxRandom(1);

        Assert.Equal(0, random.Next(1));
        Assert.Equal(0, random.Next(0));
        Assert.Equal(5, random.Next(5, 5));
        Assert.Equal(0, random.NextInt64(1));

        // the fifth
        Assert.Equal(16607021752199172844UL, Bits(random));
    }

    [Fact]
    public void NextBytes_ForASeed_NeverChanges()
    {
        // bytes(10)
        Assert.Equal([223, 130, 98, 117, 123, 162, 182, 77, 47, 14], Bytes(new PhiloxRandom(1), 10));

        // each call starts with new bits: the first three bytes of the first and the second, and then the third
        var random = new PhiloxRandom(1);
        Assert.Equal([223, 130, 98], Bytes(random, 3));
        Assert.Equal([47, 14, 190], Bytes(random, 3));
        Assert.Equal(2880178291573394738UL, Bits(random));

        // bytes(37), which ends in the fifth. Then comes the sixth
        random = new PhiloxRandom(1);
        Assert.Equal([236, 82, 4, 189, 75], Bytes(random, 37)[^5..]);
        Assert.Equal(960460491066566553UL, Bits(random));
    }

    [Fact]
    public void Methods_WhenArgumentsAreWrong_ThrowAsRandomDoesAndTakeNoNumber()
    {
        var random = new PhiloxRandom(1);

        Assert.Throws<ArgumentOutOfRangeException>("maxValue", () => random.Next(-1));
        Assert.Throws<ArgumentOutOfRangeException>("maxValue", () => random.NextInt64(-1));
        Assert.Throws<ArgumentOutOfRangeException>("minValue", () => random.Next(5, 4));
        Assert.Throws<ArgumentOutOfRangeException>("minValue", () => random.NextInt64(5, 4));
        Assert.Throws<ArgumentNullException>("buffer", () => random.NextBytes(null!));
        random.NextBytes([]);

        Assert.Equal(5599841837815857887UL, Bits(random));
    }

    [Fact]
    public void Constructor_WhenStreamIsLeftOut_IsStreamZero()
    {
        Assert.Equal(Bits(new PhiloxRandom(7, stream: 0)), Bits(new PhiloxRandom(7)));
    }

    [Fact]
    public void Methods_OfRandom_AreAllKnown()
    {
        // a later .NET can add methods. One that can be overridden has to be, or .NET decides which numbers it gives
        // the others cannot be, so the remarks of PhiloxRandom speak of them
        // NextBinaryFloat and NextInteger are new in .NET 11. They only call methods that are overridden here
        const BindingFlags Own =
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        var methods = typeof(Random).GetMethods(Own).Where(method => method.IsPublic || method.IsFamily).ToArray();
        var overridden = typeof(PhiloxRandom).GetMethods(Own).Select(method => method.ToString());

        Assert.Empty(methods.Where(method => method.IsVirtual).Select(method => method.ToString()).Except(overridden));
        Assert.Empty(methods.Where(method => !method.IsVirtual).Select(method => method.Name)
            .Except(["GetHexString", "GetItems", "GetString", "NextBinaryFloat", "NextInteger", "Shuffle"]));
    }

    [Fact]
    public void NextDouble_AfterThreadsHaveSharedItByMistake_DoesNotStayAtOneNumber()
    {
        for (var repeat = 0; repeat < 50; repeat++)
        {
            var random = new PhiloxRandom(repeat);
            Parallel.For(0, 8, _ =>
            {
                for (var i = 0; i < 2_000; i++) random.NextDouble();
            });

            // up to three can be left from an older block
            Assert.InRange(Draw(100, random.NextDouble).Distinct().Count(), 97, 100);
        }
    }

    [Fact]
    public void Streams_WhenInARow_AreIndependent()
    {
        // the average of 100 first draws varies by root(1 / 12 / 100) = 0.0289. For new Random(0), new Random(1) and so
        // on it is 0.0093, because their first draws are evenly spread
        const int Averages = 10_000;
        var averages = Enumerable.Range(0, Averages)
            .Select(seed => Enumerable.Range(1, 100).Average(stream => new PhiloxRandom(seed, stream).NextDouble()))
            .ToArray();

        // the variance of 10,000 averages has a standard error of root(2 / 10,000), which is 1.4%. Allow 5 of them
        var variance = averages.Average(average => Math.Pow(average - 0.5, 2));
        Assert.Equal(1, variance * 12 * 100, 5 * Math.Sqrt(2.0 / Averages));
    }

    private static void AssertDraws<T>(T[] expected, Func<PhiloxRandom, T> draw)
    {
        var random = new PhiloxRandom(1);
        Assert.Equal(expected, Draw(expected.Length, () => draw(random)));
    }

    private static T[] Draw<T>(int count, Func<T> draw) => [.. Enumerable.Range(0, count).Select(_ => draw())];

    /// <summary>The next 64 bits as they are, which only NextBytes shows.</summary>
    private static ulong Bits(PhiloxRandom random) => BinaryPrimitives.ReadUInt64LittleEndian(Bytes(random, 8));

    private static byte[] Bytes(PhiloxRandom random, int count)
    {
        var bytes = new byte[count];
        random.NextBytes(bytes);

        return bytes;
    }
}
