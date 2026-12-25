using System.Numerics;
using Covary.Numerics.Arithmetic;

namespace Covary.Numerics.Tests;

public class RoundingTests
{
    [Fact]
    public void AddProduct_WhenAProductIsRounded_KeepsWhatIsLost()
    {
        // the double 0.1 is a little more than a tenth, so 10 of them are more than 1, but 0.1 * 10 rounds to 1
        var exact = 10 * (Fraction)0.1 - 1;

        Assert.Equal((0, exact.ToDouble()), Rounding.AddProduct(-1, 0, 0.1, 10.0));
    }

    [Fact]
    public void AddProduct_WhenLargeTermsCancel_MatchesExactFractions()
    {
        // terms from 1e-6 to 1e6, and then the same ones taken away again, all but the first
        var random = new Random(1);
        var x = Enumerable.Range(0, 50).Select(_ => Math.Pow(10, 12 * random.NextDouble() - 6)).ToArray();
        var y = x.Select(_ => random.NextDouble() - 0.5).ToArray();
        var (sum, lost) = (0.0, 0.0);
        foreach (var (left, right) in x.Zip(y)) (sum, lost) = Rounding.AddProduct(sum, lost, left, right);
        foreach (var (left, right) in x.Zip(y).Skip(1)) (sum, lost) = Rounding.AddProduct(sum, lost, -left, right);

        var exact = ((Fraction)x[0] * (Fraction)y[0]).ToDouble();

        Assert.Equal(1, (sum + lost) / exact, 1e-14);
    }

    [Fact]
    public void AddProducts_WhenLargeTermsCancel_MatchesExactFractions()
    {
        // every length up to two of the widest vectors, so that some terms are left over
        var random = new Random(2);
        for (var length = 0; length <= 35; length++)
        {
            var x = Enumerable.Range(0, length).Select(_ => Math.Pow(10, 6 * random.NextDouble())).ToArray();
            var y = x.Select(_ => random.NextDouble() - 0.5).ToArray();
            AssertExact(x, y, 1e-30);
            AssertExact(
                x.Select(value => (float)value).ToArray(), y.Select(value => (float)value).ToArray(), 1e-12);

            // the largest Half is 65504, so take the fourth root
            AssertExact(
                x.Select(value => (Half)Math.Pow(value, 0.25)).ToArray(),
                y.Select(value => (Half)value).ToArray(),
                1e-5);
        }
    }

    /// <summary>Starts from the rounded sum with the other sign, so that only what it had lost is left.</summary>
    private static void AssertExact<T>(T[] x, T[] y, double tolerance) where T : IFloatingPointIeee754<T>
    {
        var exact = x.Zip(y).Aggregate((Fraction)0, (sum, pair) => sum + Exactly(pair.First) * Exactly(pair.Second));
        var start = -T.CreateChecked(exact.ToDouble());

        var (sum, lost) = Rounding.AddProducts(start, T.Zero, x, y);

        var error = Exactly(sum) + Exactly(lost) - Exactly(start) - exact;
        var size = x.Zip(y).Sum(pair => Math.Abs(double.CreateChecked(pair.First * pair.Second)));
        Assert.True(Math.Abs(error.ToDouble()) <= tolerance * size, $"{x.Length} terms of {typeof(T).Name}: {error}");

        static Fraction Exactly(T value) => (Fraction)double.CreateChecked(value);
    }
}
