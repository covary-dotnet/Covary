using Covary.Numerics.Algebra;
using Covary.Numerics.Arithmetic;
using static Covary.Numerics.Tests.Algebra.PolynomialTests;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Algebra;

public class PolynomialComplexRootsTests
{
    [Fact]
    public void ComplexRoots_WhenDegreeIsTwo_MatchesHandWorking()
    {
        // x^2 = -1
        AssertRoots([new(0, -1), new(0, 1)], new Polynomial(1, 0, 1), 0);

        // -0 / 2 is -0 as a double, which equals 0 but prints differently
        Assert.Equal("<0; -1>, <0; 1>", string.Join(", ", new Polynomial(1, 0, 1).ComplexRoots()));

        // 5 - 2x + x^2 = (x - 1)^2 + 4, so x - 1 = +-2i
        AssertRoots([new(1, -2), new(1, 2)], new Polynomial(5, -2, 1), 0);
        AssertRoots([2, 3], new Polynomial(6, -5, 1), 0);
        AssertRoots([1, 1], new Polynomial(1, -2, 1), 0);
    }

    [Fact]
    public void ComplexRoots_WhenDegreeIsAboveTwo_ListsRealAndComplexRootsInOrder()
    {
        // (x - 3) * (x^2 + 1) = -3 + x - 3x^2 + x^3
        AssertRoots([new(0, -1), new(0, 1), 3], new Polynomial(-3, 1, -3, 1), 1e-15);

        // x^5 - x - 1. The expected values are from Python's mpmath, to 20 digits
        AssertRoots(
            [
                new(-0.76488443360058472603, -0.35247154603172624932),
                new(-0.76488443360058472603, 0.35247154603172624932),
                new(0.18123244446987538390, -1.0839541013177106684),
                new(0.18123244446987538390, 1.0839541013177106684),
                1.1673039782614186843
            ],
            new Polynomial(-1, -1, 0, 0, 0, 1), 1e-15);
    }

    [Fact]
    public void ComplexRoots_WhenARootIsZero_ListsItEachTime()
    {
        // x^2 * (x - 3)
        AssertRoots([0, 0, 3], new Polynomial(0, 0, -3, 1), 0);
        AssertRoots([0, 0, 0, 0, 0], new Polynomial(0, 0, 0, 0, 0, 1), 0);
    }

    [Fact]
    public void ComplexRoots_WhenPolynomialIsConstant_ReturnsNoneOrThrows()
    {
        Assert.Empty(new Polynomial(5).ComplexRoots());

        var error = Assert.Throws<CalculationException>(() => new Polynomial(0).ComplexRoots());
        Assert.Contains("Every x is a root", error.Message);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(100)]
    public void ComplexRoots_WhenXToTheNIsOne_AreEvenlySpacedOnACircle(int degree)
    {
        // exp(2 * pi * i * k / n) to the power n is exp(2 * pi * i * k) = 1
        var expected = Enumerable.Range(0, degree).Select(k => Complex.FromPolarCoordinates(1, Math.Tau * k / degree));
        var coefficients = new double[degree + 1];
        coefficients[0] = -1;
        coefficients[degree] = 1;

        var roots = new Polynomial(coefficients).ComplexRoots();

        Assert.Equal(degree, roots.Length);
        Assert.All(expected, root => Assert.Contains(roots, found => Complex.Abs(found - root) < 1e-15));
    }

    [Fact]
    public void ComplexRoots_WhenRootsRangeFromTinyToHuge_KeepsTheDigitsOfEach()
    {
        double[] expected = [1e-30, 1e-8, 1, 1e8, 1e30];

        var roots = WithRoots(expected).ComplexRoots();

        Assert.Equal(expected.Length, roots.Length);
        Assert.All(roots.Zip(expected), pair => Assert.Equal(1, pair.First.Real / pair.Second, 1e-15));
        Assert.All(roots, root => Assert.Equal(0, root.Imaginary));
    }

    [Theory]
    [InlineData(1e300)]
    [InlineData(1e-300)]
    public void ComplexRoots_WhenEveryCoefficientIsScaled_DoNotChange(double scale)
    {
        AssertRoots([new(0, -1), new(0, 1), 3], scale * new Polynomial(-3, 1, -3, 1), 1e-14);
    }

    [Theory]
    [InlineData(2, 1e-7)]
    [InlineData(3, 1e-4)]
    [InlineData(4, 1e-3)]
    public void ComplexRoots_WhenARootIsRepeated_LosesDigits(int times, double tolerance)
    {
        // near a root that occurs m times, p is about (x - root)^m, so an error of 1e-16 in p is 1e-16^(1/m) in x
        AssertRoots([.. Enumerable.Repeat<Complex>(1, times), 3],
            WithRoots([.. Enumerable.Repeat(1.0, times), 3]), tolerance);
    }

    [Fact]
    public void ComplexRoots_WhenARepeatedRootHasACompanion_FindsBoth()
    {
        // (x + 3) * (x - 1)^3. If the search starts from points on one line, it does not find them
        var roots = WithRoots(-3, 1, 1, 1).ComplexRoots();

        Assert.Equal(1, roots.Count(root => (root + 3).Magnitude < 1e-12));
        Assert.Equal(3, roots.Count(root => (root - 1).Magnitude < 1e-4));
    }

    [Fact]
    public void ComplexRoots_WhenARootIsRepeatedBesideOthers_IsAsCloseAsRoundingAllows()
    {
        // (x - 11)^3 * (x - 16) * (x - 20). Rounding can move the triple root by about 1e-3, and once one came out as
        // 11.03
        AssertRoots([11, 11, 11, 16, 20], WithRoots(11, 11, 11, 16, 20), 1e-3);

        // rounding can move 300 by about 5e-5 here, and once it came out as 299.987
        var p = 1000 * WithRoots(800, 800, 300, 300) * new Polynomial(1_000_000, 1200, 1);
        AssertRoots([new(-600, -800), new(-600, 800), 300, 300, 800, 800], p, 1e-4);
    }

    [Fact]
    public void ComplexRoots_ForEveryTripleRootBesideTwoOthersUpToTwenty_KeepsThreeDigits()
    {
        // one of these 3,420 once came out 0.3% off, and a sample would probably miss it. So this tries them all, and
        // takes longer than other tests
        for (var a = 1; a <= 20; a++)
        {
            var cube = WithRoots(a, a, a);
            for (var b = 1; b <= 20; b++)
                for (var c = b + 1; c <= 20; c++)
                {
                    if (b == a || c == a) continue;

                    var roots = (cube * new Polynomial(b * c, -b - c, 1)).ComplexRoots();

                    Assert.Equal(3, roots.Count(root => (root - a).Magnitude <= 1e-3 * a));
                    Assert.Single(roots, root => (root - b).Magnitude <= 1e-8 * b);
                    Assert.Single(roots, root => (root - c).Magnitude <= 1e-8 * c);
                }
        }
    }

    [Fact]
    public void ComplexRoots_WhenRoundingMixesTwoGroups_ThrowsCalculationException()
    {
        // 6 eight times, 6.0241, 7.00461, and 8 twice. Rounding spreads the 6 so far that an answer once had three
        // roots beside 8
        var p = new Polynomial(
            3601950573.4378557, -6815237133.600328, 5904711285.79789, -3097512562.0396056, 1095718746.3064559,
            -275344954.1623425, 50399097.404279195, -6770198.34576108, 662397.5430100425, -46033.09874590091,
            2156.783555622535, -61.167956931506346, 0.7940929216770888);

        Assert.Throws<CalculationException>(() => p.ComplexRoots());
    }

    [Theory]
    [InlineData(5, 1e-12)]
    [InlineData(10, 1e-8)]
    [InlineData(15, 1e-5)]
    [InlineData(18, 1e-2)]
    public void ComplexRoots_WhenDegreeRises_LosesDigitsButStaysReal(int degree, double tolerance)
    {
        // Wilkinson's polynomials, as for RealRoots
        var wholeNumbers = Enumerable.Range(1, degree).Select(i => (double)i).ToArray();

        var roots = WithRoots(wholeNumbers).ComplexRoots();

        Assert.All(roots, root => Assert.Equal(0, root.Imaginary));
        Assert.All(roots.Zip(wholeNumbers), pair => Assert.Equal(pair.Second, pair.First.Real, tolerance));
    }

    [Fact]
    public void ComplexRoots_WhenRoundingHidesEveryDigit_ThrowsCalculationException()
    {
        var twenty = Enumerable.Range(1, 20).Select(i => (double)i).ToArray();

        Assert.Throws<CalculationException>(() => WithRoots(twenty).ComplexRoots());
        Assert.Throws<CalculationException>(() => WithRoots([.. Enumerable.Repeat(1.0, 11)]).ComplexRoots());
    }

    [Fact]
    public void ComplexRoots_WhenThePowersOverflow_ThrowsCalculationException()
    {
        // x^200 - 10000x^199 - 1 has a root near 10000, and 10000^200 = 1e800
        var coefficients = new double[201];
        coefficients[0] = -1;
        coefficients[199] = -10000;
        coefficients[200] = 1;

        var error = Assert.Throws<CalculationException>(() => new Polynomial(coefficients).ComplexRoots());
        Assert.Contains("too large for a double", error.Message);
    }

    [Fact]
    public void ComplexRoots_WhenTheFactorsAreMultiplied_GiveThePolynomialBack()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 50; trial++)
        {
            var coefficients = new double[random.Next(2, 14)];
            for (var i = 0; i < coefficients.Length; i++) coefficients[i] = 2 * random.NextDouble() - 1;

            var product = MultiplyFactors(coefficients[^1], new Polynomial(coefficients).ComplexRoots());

            Assert.Equal(coefficients.Length, product.Length);
            Assert.All(coefficients.Zip(product), pair => Assert.Equal(pair.First, pair.Second.ToDouble(), 1e-11));
        }
    }

    /// <summary>top * (x - first) * (x - second) and so on, in exact fractions.</summary>
    private static Fraction[] MultiplyFactors(double top, Complex[] roots)
    {
        Fraction[] product = [(Fraction)top];

        // each a + bi must have an exact conjugate. The factor of both is (x - a)^2 + b^2 = a^2 + b^2 - 2ax + x^2
        foreach (var root in roots.Where(root => root.Imaginary >= 0))
        {
            Assert.Single(roots, other => other == Complex.Conjugate(root));

            var (a, b) = ((Fraction)root.Real, (Fraction)root.Imaginary);
            product = Multiply(product, root.Imaginary == 0 ? [-a, 1] : [a * a + b * b, -2 * a, 1]);
        }

        return product;
    }

    private static Fraction[] Multiply(Fraction[] a, Fraction[] b)
    {
        var product = new Fraction[a.Length + b.Length - 1];
        for (var i = 0; i < a.Length; i++)
        {
            for (var j = 0; j < b.Length; j++) product[i + j] += a[i] * b[j];
        }

        return product;
    }

    private static void AssertRoots(Complex[] expected, Polynomial polynomial, double tolerance)
    {
        var roots = polynomial.ComplexRoots();

        Assert.Equal(expected.Length, roots.Length);
        Assert.All(roots.Zip(expected), pair => Assert.True(
            Complex.Abs(pair.First - pair.Second) <= tolerance, $"{pair.First} is not close to {pair.Second}"));
    }
}
