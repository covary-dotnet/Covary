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
}
