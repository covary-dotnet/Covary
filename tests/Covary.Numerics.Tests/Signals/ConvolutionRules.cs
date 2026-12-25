using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

public class ConvolutionRules
{
    // whole numbers of up to 7 digits, so that no sum of their products reaches 2^53, and lists of up to 1000 of them
    private static Generator<long[]> List { get; } =
        from length in Generate.Between(1, 50)
        from digits in Generate.Between(-9, 9).Array(length, length)
        from powers in Generate.Elements(0, 0, 0, 6).Array(1, 5)
        from copies in Generate.Frequency((3, Generate.Constant(1)), (1, Generate.Between(1, 20)))
        select Enumerable.Range(0, digits.Length * copies)
            .Select(i => digits[i % digits.Length] * (long)Math.Pow(10, powers[i % powers.Length]))
            .ToArray();

    private static Generator<int> Scale { get; } = Generate.Elements(0, 0, -20, 20, -400, 400);

    [Fact]
    public void OfAndByFourierTransform_ForWholeNumbers_AreTheDoubleSum() =>
        Property.ForAll(List, List, Scale, (a, b, power) =>
        {
            Property.Cover(a.Length == 1 || b.Length == 1, 2, "a single value");
            Property.Cover(a.Length > 100 || b.Length > 100, 15, "a long list");
            Property.Cover(a.Length != b.Length, 80, "two lengths");
            var expected = Products(a, b);

            // powers of 2 change no digits
            var (x, y) = (Scaled(a, power), Scaled(b, power));

            Assert.Equal(expected.Select(sum => Math.ScaleB(sum, 2 * power)), Convolution.Of(x, y));

            // the remarks promise a few times 1e-16 of |a| |b|
            var fast = Convolution.ByFourierTransform(x, y);
            var size = Norm(a) * Norm(b);
            Assert.Equal(expected.Length, fast.Length);
            for (var k = 0; k < fast.Length; k++)
            {
                Assert.InRange(Math.Abs(Math.ScaleB(fast[k], -2 * power) - expected[k]), 0, 2e-15 * size);
            }
        }).CheckOn(200);

    private static long[] Products(long[] a, long[] b)
    {
        var sums = new long[a.Length + b.Length - 1];
        for (var i = 0; i < a.Length; i++)
            for (var j = 0; j < b.Length; j++)
                sums[i + j] += a[i] * b[j];

        return sums;
    }

    private static double[] Scaled(long[] values, int power) =>
        [.. values.Select(value => Math.ScaleB(value, power))];

    private static double Norm(long[] values) => Math.Sqrt(values.Sum(value => (double)value * value));
}
