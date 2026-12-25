using Covary.Numerics.Arithmetic;

namespace Covary.Numerics.Tests;

public class DoubleDoubleTests
{
    // the unit of the error bounds, 2^-106
    private static readonly Fraction Unit = new(1, System.Numerics.BigInteger.One << 106);

    [Fact]
    public void Add_WhenANumberIsFarBelowTheLastDigitOfADouble_KeepsIt()
    {
        DoubleDouble one = 1;

        Assert.Equal(new DoubleDouble(1, 1e-20), one + 1e-20);
        Assert.Equal(1e-20, (one + 1e-20 - 1).High);
        Assert.Equal(0, 1 + 1e-20 - 1);
    }

    [Fact]
    public void Multiply_ForAShareThatADoubleCannotHold_ShowsWhatItIsOffBy()
    {
        // the double nearest to 1/10 is 1/10 + 2^-54 / 10, so 10 of them are 1 + 2^-54
        Assert.Equal(new DoubleDouble(1, Math.ScaleB(1, -54)), (DoubleDouble)0.1 * 10);
    }

    [Fact]
    public void Sqrt_OfTwo_Has32Digits()
    {
        // 1.41421356237309504880168872420969807856967187537694 in two parts
        var root = DoubleDouble.Sqrt(2);

        Assert.Equal(1.4142135623730951, root.High);
        Assert.Equal(-9.667293313452913e-17, root.Low, 2e-32);
        Assert.Equal(new DoubleDouble(3), DoubleDouble.Sqrt(9));
        Assert.Equal(1e-150, DoubleDouble.Sqrt(1e-300).High);
    }

    [Theory]
    [InlineData(0)] // pairs of any size
    [InlineData(1)] // the second is nearly the first with the other sign, so that sums cancel
    [InlineData(2)] // low parts of 0 and of half a last digit
    public void Operators_ForRandomPairs_StayWithinTheirErrorBounds(int kind)
    {
        var random = new Random(11 + kind);
        for (var trial = 0; trial < 2000; trial++)
        {
            var a = Pair(random, kind);
            var b = kind == 1 ? -a * (1 + Math.ScaleB(random.Next(-3, 4), -52)) : Pair(random, kind);
            var (x, y) = (Exactly(a), Exactly(b));

            AssertWithin(3, x + y, a + b);
            AssertWithin(3, x - y, a - b);
            AssertWithin(5, x * y, a * b);
            AssertWithin(16, x / y, a / b);
            AssertWithin(0, -x, -a);
        }
    }

    [Fact]
    public void Sqrt_ForRandomPairs_GivesTheNumberBackWhenSquared()
    {
        var random = new Random(5);
        for (var trial = 0; trial < 500; trial++)
        {
            var pair = Pair(random, 0);
            if (pair.High < 0) pair = -pair;
            var root = Exactly(DoubleDouble.Sqrt(pair));

            // twice the error of the root, which Newton's step leaves at about 2^-106
            var off = root * root / Exactly(pair) - 1;
            Assert.InRange(off.ToDouble(), -Math.ScaleB(8, -106), Math.ScaleB(8, -106));
        }
    }

    private static DoubleDouble Pair(Random random, int kind)
    {
        var high = (random.NextDouble() - 0.5) * Math.ScaleB(1, random.Next(-40, 41));
        var half = Math.ScaleB(Math.BitIncrement(Math.Abs(high)) - Math.Abs(high), -1);
        var low = kind == 2 ? random.Next(-1, 2) * half / 2 : (random.NextDouble() * 2 - 1) * half;

        return new(high, low);
    }

    private static Fraction Exactly(DoubleDouble pair) => (Fraction)pair.High + (Fraction)pair.Low;

    private static void AssertWithin(int units, Fraction exact, DoubleDouble pair)
    {
        var off = Exactly(pair) - exact;
        if (off < 0) off = -off;
        var size = exact < 0 ? -exact : exact;

        Assert.True(off <= units * Unit * size, $"{pair} is off by {off.ToDouble()}");

        // the low part is no more than half a last digit of the high one
        Assert.Equal(pair.High, pair.High + pair.Low);
    }
}
