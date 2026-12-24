using Covary.Numerics.Distributions;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class GammaFunctionTests
{
    [Theory]
    [InlineData(1, 1)] // 0!
    [InlineData(2, 1)] // 1!
    [InlineData(5, 24)] // 4!
    [InlineData(21, 2_432_902_008_176_640_000)] // 20!
    public void Log_WhenXIsWhole_IsTheLogOfAFactorial(double x, double factorial)
    {
        Assert.Equal(Math.Log(factorial), GammaFunction.Log(x), 1e-14);
    }

    [Fact]
    public void Log_WhenXIsHalfway_ComesFromTheRootOfPi()
    {
        // gamma(1/2) = root(pi), and gamma(x + 1) = x * gamma(x)
        Assert.Equal(0.5 * Math.Log(Math.PI), GammaFunction.Log(0.5), 1e-14);
        Assert.Equal(Math.Log(2.5 * 1.5 * 0.5 * Math.Sqrt(Math.PI)), GammaFunction.Log(3.5), 1e-14);
    }

    [Theory]
    [InlineData(1e-10, 23.0258509298827352)]
    [InlineData(0.1, 2.2527126517342059)]
    [InlineData(14.5, 23.8627658416890849)]
    [InlineData(1000.5, 5908.67417584867749)]
    [InlineData(1_000_000, 12_815_504.5691476117)]
    public void Log_WhenComparedWithHighPrecisionValues_Agrees(double x, double expected)
    {
        // expected values are to 40 digits, from Python's mpmath
        Assert.Equal(expected, GammaFunction.Log(x), 1e-14 * Math.Max(1, expected));
    }

    [Theory]
    [InlineData(0.99, 0.00585480676470978145)]
    [InlineData(1, 0)]
    [InlineData(1.000000001, -5.77215711838103952e-10)]
    [InlineData(1.02, -0.0112184893297700962)]
    [InlineData(1.9800001, -0.00832611677302170041)]
    [InlineData(2, 0)]
    [InlineData(2.000001101707997, 4.65785274310595755e-7)]
    public void Log_WhenTheAnswerIsNearZero_KeepsItsDigits(double x, double expected)
    {
        // from mpmath, as above
        Assert.Equal(expected, GammaFunction.Log(x), 1e-13 * Math.Abs(expected));
    }

    [Fact]
    public void Digamma_WhenXIsWholeOrHalfway_MatchesTheFormulas()
    {
        // digamma(1) = -euler, and digamma(x + 1) = digamma(x) + 1 / x. So digamma(4) = -euler + 1 + 1/2 + 1/3
        const double Euler = 0.577215664901532861;
        Assert.Equal(-Euler, GammaFunction.Digamma(1), 1e-14);
        Assert.Equal(-Euler + 1 + 1 / 2.0 + 1 / 3.0, GammaFunction.Digamma(4), 1e-14);

        Assert.Equal(-Euler - 2 * Math.Log(2), GammaFunction.Digamma(0.5), 1e-14);
    }

    [Theory]
    [InlineData(1e-10, -1.00000000005772153e10)]
    [InlineData(0.1, -10.4237549404110762)]
    [InlineData(1.4616321449683622, -9.24126552172942752e-17)] // the double nearest to the root
    [InlineData(14.5, 2.63926972534898612)]
    [InlineData(1_000_000, 13.8155100579641908)]
    [InlineData(-52_562_017_010.95916, 0.33405702502976271)] // the two parts nearly cancel
    [InlineData(-0.504083, 7.38825669684261533e-8)] // close to a root
    [InlineData(-1.0000000001, 9.9999991730191428e9)] // close to where it is infinite
    [InlineData(-14.000001, 1.00000267509184118e6)]
    [InlineData(-1_000_000.25, 16.9571039615538278)]
    public void Digamma_WhenComparedWithHighPrecisionValues_Agrees(double x, double expected)
    {
        // expected values are to 40 digits, from Python's mpmath
        Assert.Equal(expected, GammaFunction.Digamma(x), 1e-14 * Math.Max(1, Math.Abs(expected)));
    }

    [Fact]
    public void Digamma_WhenXIsDoubled_FollowsTheDuplicationFormula()
    {
        // the derivative of the log of gamma(x) * gamma(x + 1/2) = 2^(1 - 2x) * root(pi) * gamma(2x)
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var x = -10 + 30 * random.NextDouble();
            var first = GammaFunction.Digamma(x);
            var second = GammaFunction.Digamma(x + 0.5);

            var tolerance = 1e-14 * (1 + Math.Abs(first) + Math.Abs(second));
            Assert.Equal((first + second) / 2 + Math.Log(2), GammaFunction.Digamma(2 * x), tolerance);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(-1e300)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void DigammaAndTrigamma_WhenXIsNotFiniteOrTheAnswerIsNot_ThrowArgumentOutOfRangeException(double x)
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => GammaFunction.Digamma(x));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => GammaFunction.Trigamma(x));
    }

    [Fact]
    public void Trigamma_WhenXIsWholeOrAHalf_MatchesTheKnownSums()
    {
        // trigamma(1) = 1 + 1/4 + 1/9 + ... = pi^2 / 6, and trigamma(3) leaves the first two out
        Assert.Equal(Math.PI * Math.PI / 6, GammaFunction.Trigamma(1), 1e-14);
        Assert.Equal(Math.PI * Math.PI / 6 - 1 - 1 / 4.0, GammaFunction.Trigamma(3), 1e-14);
        Assert.Equal(Math.PI * Math.PI / 2, GammaFunction.Trigamma(0.5), 1e-14);
    }

    [Theory]
    [InlineData(1e-300, double.PositiveInfinity)] // 1e600
    [InlineData(1e-100, 9.99999999999999960e199)]
    [InlineData(0.1, 101.433299150792748)]
    [InlineData(14.5, 0.0713982561516469575)]
    [InlineData(1_000_000, 1.00000050000016667e-6)]
    [InlineData(1e300, 9.99999999999999947e-301)]
    [InlineData(-0.504083, 8.93979854541454205)]
    [InlineData(-14.000001, 1.00000000150002184e12)]
    [InlineData(-52_562_017_010.95916, 602.850670556476555)]
    public void Trigamma_WhenComparedWithHighPrecisionValues_Agrees(double x, double expected)
    {
        // expected values are to 40 digits or more, from Python's mpmath
        Assert.Equal(expected, GammaFunction.Trigamma(x), double.IsFinite(expected) ? 1e-14 * expected : 0);
    }

    [Theory]
    [InlineData(1e-10)]
    [InlineData(0.3)]
    [InlineData(1)]
    [InlineData(5)]
    public void RegularizedLowerAndUpper_WhenShapeIsWhole_MatchTheFormulas(double x)
    {
        // the area under exp(-t) from 0 to x is 1 - exp(-x)
        Assert.Equal(new Exponential(1).CumulativeProbability(x), GammaFunction.RegularizedLower(1, x), 1e-14 * x);
        Assert.Equal(Math.Exp(-x), GammaFunction.RegularizedUpper(1, x), 1e-14);

        // integrating t^2 * exp(-t) by parts twice, the area above x is (x^2 + 2x + 2) * exp(-x), and gamma(3) = 2
        Assert.Equal((x * x / 2 + x + 1) * Math.Exp(-x), GammaFunction.RegularizedUpper(3, x), 1e-14);
    }

    [Theory]
    [InlineData(0.5, 1e-20, 1.12837916709551254e-10)]
    [InlineData(2.5, 1, 0.150854963915390364)]
    [InlineData(100, 40, 1.20625420530865135e-15)]
    [InlineData(100, 110, 0.841721329939912906)]
    [InlineData(1_000_000, 995_000, 2.74958035927007075e-7)]
    [InlineData(1_000_000, 1_000_000, 0.500132980760872591)]
    public void RegularizedLower_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double shape, double x, double expected)
    {
        // expected values are the series for the area, added up to 38 digits in Python's mpmath
        Assert.Equal(expected, GammaFunction.RegularizedLower(shape, x), 2e-13 * expected);
    }

    [Theory]
    [InlineData(1e-300, 0.5, 5.59773594776160826e-301)]
    [InlineData(1e-14, 1, 2.19383934395522518e-15)]
    [InlineData(1e-10, 1e-300, 6.90198288414709482e-8)]
    [InlineData(1e-6, 1, 2.19384158870509232e-7)]
    [InlineData(0.001, 0.5, 5.60066656470749889e-4)]
    [InlineData(0.05, 1.04, 0.0107964158066060182)]
    [InlineData(0.3, 1e-5, 0.964764639384437423)]
    [InlineData(0.99, 1.98, 0.135833832408986557)]
    [InlineData(2.5, 60, 3.13857977275529602e-24)]
    [InlineData(100, 110, 0.158278670060087094)]
    [InlineData(1000, 1200, 1.2881606086281433e-9)]
    [InlineData(1_000_000, 1_005_000, 2.98749014011463485e-7)]
    public void RegularizedUpper_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double shape, double x, double expected)
    {
        // from mpmath, as above. Between 0.02 and 0.1 the rounding in the log of gamma costs the most
        Assert.Equal(expected, GammaFunction.RegularizedUpper(shape, x), 5e-13 * expected);
    }

    [Fact]
    public void RegularizedUpper_WhenShapeIsNearZeroOrAHalf_MatchesTheFormulas()
    {
        for (var x = 1e-3; x < 100; x *= 1.3)
        {
            // t^(shape - 1) is nearly 1 / t for a tiny shape, and gamma(shape) nearly 1 / shape
            var tiny = 1e-17 * ExponentialIntegral.E1(x);
            Assert.Equal(tiny, GammaFunction.RegularizedUpper(1e-17, x), 1e-13 * tiny);

            // t = u^2 turns the area for a shape of 1/2 into that under exp(-u^2)
            var half = ErrorFunction.Erfc(Math.Sqrt(x));
            Assert.Equal(half, GammaFunction.RegularizedUpper(0.5, x), 1e-13 * half);
        }
    }

    [Fact]
    public void RegularizedUpper_WhenTheMethodChangesWithTheShapeOrX_DoesNotJump()
    {
        // up to a shape of 1 a series takes the 1 away on paper, and from x = shape + 1 on there is a fraction
        for (var shape = 1e-15; shape < 1; shape *= 3)
        {
            var above = GammaFunction.RegularizedUpper(shape, shape + 1);
            Assert.Equal(above, GammaFunction.RegularizedUpper(shape, Math.BitDecrement(shape + 1)), 1e-12 * above);
        }

        foreach (var x in new[] { 1e-300, 1e-9, 0.4, 1.9 })
        {
            Assert.Equal(Math.Exp(-x), GammaFunction.RegularizedUpper(Math.BitDecrement(1.0), x), 1e-14);
        }
    }

    [Theory]
    [InlineData(1e8, 99_950_000, 2.85464213995862614e-7)]
    [InlineData(1e12, 1e12 - 6e6, 9.86516761964555049e-10)]
    [InlineData(1e16, 1e16, 0.500000001329807601)]
    [InlineData(1e16, 1e16 + 1e8, 0.841344746068542953)]
    [InlineData(1e20, 1e20 - 1e10, 0.158655080486903867)]
    public void RegularizedLower_WhenShapeIsLarge_KeepsItsDigits(double shape, double x, double expected)
    {
        // expected values are the integral of the density in 45 digits, from Python's mpmath
        Assert.Equal(expected, GammaFunction.RegularizedLower(shape, x), 2e-13 * expected);
    }

    [Theory]
    [InlineData(1e8, 100_050_000, 2.87842968685278105e-7)]
    [InlineData(1e12, 1e12 + 3e7, 4.95107250503953603e-198)]
    [InlineData(1e16, 1e16, 0.499999998670192399)]
    [InlineData(1e16, 1e16 + 1e8, 0.158655253931457047)]
    [InlineData(1e20, 1e20 + 3e11, 4.90668816296921484e-198)]
    public void RegularizedUpper_WhenShapeIsLarge_KeepsItsDigits(double shape, double x, double expected)
    {
        // from mpmath, as above
        Assert.Equal(expected, GammaFunction.RegularizedUpper(shape, x), 2e-13 * expected);
    }

    [Fact]
    public void RegularizedLowerAndUpper_WhenTheMethodChangesWithTheShape_DoNotJump()
    {
        // from a shape of 5e7 on, a normal curve with a correction takes over from the series and the fraction
        // the next double below it is so close that, as far from its mean, the areas are the same but for rounding
        const double Shape = 5e7;
        var justBelow = Math.BitDecrement(Shape);
        for (var deviations = -30.0; deviations <= 30; deviations += 0.25)
        {
            var distance = Math.Round(deviations * Math.Sqrt(Shape));
            var lower = GammaFunction.RegularizedLower(Shape, Shape + distance);
            var upper = GammaFunction.RegularizedUpper(Shape, Shape + distance);

            Assert.Equal(GammaFunction.RegularizedLower(justBelow, justBelow + distance), lower, 5e-13 * lower);
            Assert.Equal(GammaFunction.RegularizedUpper(justBelow, justBelow + distance), upper, 5e-13 * upper);
            Assert.Equal(1, lower + upper, 1e-15);
        }
    }

    [Theory]
    [InlineData(1e8)]
    [InlineData(1e300)]
    public void RegularizedLowerAndUpper_WhenShapeIsLargeAndXIsFarOut_AreZeroOrOne(double shape)
    {
        Assert.Equal(0, GammaFunction.RegularizedLower(shape, 0));
        Assert.Equal(1, GammaFunction.RegularizedUpper(shape, 1));
        Assert.Equal(1, GammaFunction.RegularizedLower(shape, 2 * shape));
        Assert.Equal(0, GammaFunction.RegularizedUpper(shape, double.PositiveInfinity));
        Assert.Equal(double.NaN, GammaFunction.RegularizedLower(shape, double.NaN));
    }

    [Fact]
    public void RegularizedLowerAndUpper_WhenXIsAtAnEnd_AreZeroOrOne()
    {
        Assert.Equal(0, GammaFunction.RegularizedLower(2.5, 0));
        Assert.Equal(1, GammaFunction.RegularizedUpper(2.5, 0));
        Assert.Equal(1, GammaFunction.RegularizedLower(2.5, double.PositiveInfinity));
        Assert.Equal(0, GammaFunction.RegularizedUpper(2.5, double.PositiveInfinity));
        Assert.Equal(double.NaN, GammaFunction.RegularizedLower(2.5, double.NaN));
    }

    [Fact]
    public void RegularizedLowerAndUpper_WhenNearlyAllOfTheAreaIsOnOneSide_AreNeverAboveOne()
    {
        for (var shape = 1e-20; shape < 1e-3; shape *= 1.5)
        {
            Assert.InRange(GammaFunction.RegularizedLower(shape, 0.9), 0.99, 1);
        }

        for (var x = 1e-300; x < 1e-20; x *= 7)
        {
            Assert.InRange(GammaFunction.RegularizedUpper(0.9, x), 0.99, 1);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Members_WhenASettingIsNotAboveZeroOrNotFinite_ThrowArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => GammaFunction.Log(setting));
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => GammaFunction.RegularizedLower(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => GammaFunction.RegularizedUpper(setting, 1));
    }

    [Fact]
    public void RegularizedLowerAndUpper_WhenXIsBelowZero_ThrowArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => GammaFunction.RegularizedLower(1, -0.1));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => GammaFunction.RegularizedUpper(1, -0.1));
    }

    [Fact]
    public void RegularizedLowerAndUpper_WhenXIsZeroAndOneOverShapeOverflows_AreZeroAndOne()
    {
        // 1 / 5e-324 is infinite, and the series never ended
        Assert.Equal(0, GammaFunction.RegularizedLower(double.Epsilon, 0));
        Assert.Equal(1, GammaFunction.RegularizedUpper(double.Epsilon, 0));

        // all of the area but about 690 * shape is so close to 0 that it lies below every other double
        Assert.Equal(1, GammaFunction.RegularizedLower(double.Epsilon, 1e-300));
        Assert.Equal(0, GammaFunction.RegularizedUpper(double.Epsilon, 1e-300), 1e-300);
    }
}
