using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class StudentTTests
{
    [Theory]
    [InlineData(-1000)]
    [InlineData(-2)]
    [InlineData(-0.5)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(1.999)]
    [InlineData(30)]
    public void Members_WhenOneDegreeOfFreedom_MatchTheFormulas(double x)
    {
        var t = new StudentT(1);

        // the area under 1 / (1 + x^2) is atan(x), which runs from -pi / 2 to pi / 2, so the whole area is pi
        Assert.Equal(1 / (Math.PI * (1 + x * x)), t.Density(x), 1e-14);
        Assert.Equal(-Math.Log(Math.PI * (1 + x * x)), t.LogDensity(x), 1e-14);
        Assert.Equal(0.5 + Math.Atan(x) / Math.PI, t.CumulativeProbability(x), 1e-14);
    }

    [Theory]
    [InlineData(-1000)]
    [InlineData(-2)]
    [InlineData(-0.5)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(1.999)]
    [InlineData(30)]
    public void Members_WhenTwoDegreesOfFreedom_MatchTheFormulas(double x)
    {
        var t = new StudentT(2);

        // x / root(2 + x^2) has slope 2 / (2 + x^2)^(3/2), and runs from -1 to 1
        Assert.Equal(Math.Pow(2 + x * x, -1.5), t.Density(x), 1e-14);
        Assert.Equal(0.5 + 0.5 * x / Math.Sqrt(2 + x * x), t.CumulativeProbability(x), 1e-14);
    }

    [Fact]
    public void Members_WhenThereIsAMedianAndAScale_MatchHandWorking()
    {
        // 5 is 1 scale above the median. With the formulas above, the density there is (2 + 1)^(-3/2) for each 2 of x,
        // and the area below it is 1/2 + 1/2 * 1 / root(3)
        var t = new StudentT(2, median: 3, scale: 2);

        Assert.Equal(Math.Pow(3, -1.5) / 2, t.Density(5), 1e-15);
        Assert.Equal(Math.Log(Math.Pow(3, -1.5) / 2), t.LogDensity(5), 1e-14);
        Assert.Equal(0.5 + 0.5 / Math.Sqrt(3), t.CumulativeProbability(5), 1e-14);
        Assert.Equal(0.5 - 0.5 / Math.Sqrt(3), t.ProbabilityAbove(5), 1e-14);
        Assert.Equal(5, t.Quantile(0.5 + 0.5 / Math.Sqrt(3)), 1e-13);
        Assert.Equal(3, t.Mean);

        // 2.5^2 * 4 / (4 - 2)
        Assert.Equal(12.5, new StudentT(4, median: 0, scale: 2.5).Variance);
    }

    [Theory]
    [InlineData(1e-307)]
    [InlineData(1e-9)]
    [InlineData(0.025)]
    [InlineData(0.3)]
    [InlineData(0.5)]
    [InlineData(0.9)]
    [InlineData(0.995)]
    public void Quantile_WhenOneOrTwoDegreesOfFreedom_MatchesTheFormulas(double probability)
    {
        // solve the formulas above for x
        // 1: x = tan(pi * (p - 1/2)) = -1 / tan(pi * p). At p = 0.975, x = 12.7
        // 2: with a = 2p - 1, x = a * root(2 / (1 - a^2)), and 1 - a^2 = 4 * p * (1 - p). At p = 0.975, x = 4.30
        var one = -1 / Math.Tan(Math.PI * probability);
        var two = (2 * probability - 1) * Math.Sqrt(2 / (4 * probability * (1 - probability)));

        // the 1e-15 is for p = 0.5, where x is 0 and the formula for 1 rounds to -6e-17
        Assert.Equal(one, new StudentT(1).Quantile(probability), 1e-13 * Math.Abs(one) + 1e-15);
        Assert.Equal(two, new StudentT(2).Quantile(probability), 1e-13 * Math.Abs(two) + 1e-15);
    }

    [Theory]
    [InlineData(4, 2.5, 3.33832724059940725e-2)]
    [InlineData(4, 100, 2.99800104949623090e-8)]
    [InlineData(10, 1.5, 8.22536632227200905e-2)]
    [InlineData(30, 10, 2.28762570411480660e-11)]
    [InlineData(100, 2, 2.41060893655668398e-2)]
    [InlineData(100, 10, 4.95084449229706959e-17)]
    [InlineData(10_000, 2.5, 6.21760977529184843e-3)]
    [InlineData(1_000_000, 2.5, 6.20974475108162310e-3)]
    [InlineData(1, 1e200, 3.18309886183790681e-201)] // x * x is too large for a double, and the area is 1 / (pi * x)
    [InlineData(1.5, 1e180, 3.7708524320162463e-271)] // from mpmath
    [InlineData(1e10, 3, 1.34989803495395384e-3)]
    [InlineData(1e10, 8, 6.22096123106705687e-16)]
    [InlineData(1e100, 8, 6.22096057427178412e-16)]
    public void ProbabilityAbove_WhenComparedWithPython_KeepsItsDigits(double degrees, double x, double expected)
    {
        // expected values are to 50 digits, from Python's decimal module. For even degrees v and c = v / (v + x^2),
        // the area between -x and x is x / root(v + x^2) * (1 + 1/2 * c + (1 * 3) / (2 * 4) * c^2 + ...), v / 2 terms
        // from 1e10 on they are integrals of the density in mpmath, to 30 digits, and at 1e100 those of a normal
        Assert.Equal(expected, new StudentT(degrees).ProbabilityAbove(x), 5e-14 * expected);
    }

    [Theory]
    [InlineData(4, 0.975, 2.776445105197794)]
    [InlineData(4, 0.995, 4.604094871349993)]
    [InlineData(10, 0.975, 2.228138851986275)]
    [InlineData(24, 0.975, 2.063898561628026)]
    [InlineData(30, 0.975, 2.042272456301238)]
    [InlineData(100, 0.95, 1.660234326085340)]
    public void Quantile_WhenComparedWithATable_Agrees(double degrees, double probability, double expected)
    {
        // the numbers in the table at the back of a statistics book, with more digits
        // they come from the sum above in Python's decimal module, by halving the gap around x
        Assert.Equal(expected, new StudentT(degrees).Quantile(probability), 1e-12);
    }

    [Fact]
    public void Quantile_WhenTheDensityNearlyRunsOut_KeepsItsDigits()
    {
        // the density there is 2.5e-324, and the closest double is 5e-324, twice as large
        // from mpmath with 60 digits, by solving for x in the area under a beta that equals the tail
        var expected = -8.1704245835290421e146;

        Assert.Equal(expected, new StudentT(1.2).Quantile(1.7e-177), Math.Abs(expected) * 1e-13);
    }

    [Fact]
    public void Quantile_WhenTheSquareOfTheAnswerIsTooLarge_StillUndoesCumulativeProbability()
    {
        var t = new StudentT(1.5);
        var x = t.Quantile(1e-300);

        Assert.InRange(x, -1e200, -1e199);
        Assert.Equal(1e-300, t.CumulativeProbability(x), 1e-312);
    }

    [Fact]
    public void Quantile_WhenProbabilityIsAHalf_IsZeroAndNotMinusZero()
    {
        // Assert.Equal(0, ...) accepts -0, but it prints as "-0"
        Assert.Equal("0", new StudentT(3).Quantile(0.5).ToString());
    }

    [Fact]
    public void Members_WhenThereAreManyDegreesOfFreedom_AgreeWithTheNormal()
    {
        var t = new StudentT(1_000_000);
        var normal = Normal.FromStandardDeviation(0, 1);

        // for v degrees of freedom the two differ by a few times 1 / v
        foreach (var x in new[] { -4, -1.5, 0, 1, 3 })
        {
            Assert.Equal(normal.Density(x), t.Density(x), 1e-5);
            Assert.Equal(normal.CumulativeProbability(x), t.CumulativeProbability(x), 1e-5);
        }

        Assert.Equal(normal.Quantile(0.975), t.Quantile(0.975), 1e-5);
    }

    [Theory]
    [InlineData(4, 100, -20.541944080205773868)]
    [InlineData(100, 10_000, -698.60477216871359683)]
    [InlineData(100, 100_000, -931.16581656613745838)] // exp(-931) rounds to 0
    [InlineData(1e10, 8, -32.9189384340296732)]
    [InlineData(1.5, 1e200, -1151.8623653967195273)] // the square of x is too large for a double
    public void LogDensity_WhenFarFromTheMean_KeepsItsDigits(double degrees, double x, double expected)
    {
        // expected values are the log of the density with its gamma functions, to 40 digits, from Python's mpmath
        var t = new StudentT(degrees);

        Assert.Equal(expected, t.LogDensity(x), 1e-14 * Math.Abs(expected));
        Assert.Equal(Math.Exp(expected), t.Density(x), 1e-12 * Math.Exp(expected));
    }

    [Fact]
    public void DensityAndCumulativeProbability_WhenGivenNaNOrInfinity_ReturnNaNOrTheLimit()
    {
        var t = new StudentT(3);

        Assert.Equal(double.NaN, t.Density(double.NaN));
        Assert.Equal(0, t.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, t.LogDensity(double.NaN));
        Assert.Equal(double.NegativeInfinity, t.LogDensity(double.PositiveInfinity));
        Assert.Equal(double.NaN, t.CumulativeProbability(double.NaN));
        Assert.Equal(0, t.CumulativeProbability(double.NegativeInfinity));
        Assert.Equal(1, t.CumulativeProbability(double.PositiveInfinity));
    }

    [Theory]
    [InlineData(1, double.NaN, double.NaN)]
    [InlineData(2, 0, double.PositiveInfinity)]
    [InlineData(3, 0, 3)] // 3 / (3 - 2)
    [InlineData(10, 0, 1.25)] // 10 / (10 - 2)
    public void MeanAndVariance_WhenThereAreFewDegreesOfFreedom_SayWhatDoesNotExist(
        double degrees, double mean, double variance)
    {
        var t = new StudentT(degrees);

        Assert.Equal(mean, t.Mean);
        Assert.Equal(variance, t.Variance);
        Assert.Equal(Math.Sqrt(variance), t.StandardDeviation);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(100)]
    [InlineData(1e16)]
    public void Sample_WhenDrawnManyTimes_MatchesCumulativeProbability(double degrees)
    {
        const int Count = 100_000;
        var t = new StudentT(degrees);

        var draws = t.Sample(new Random(1), Count);

        foreach (var x in new[] { -3, -1, 0, 0.5, 2, 4 })
        {
            AssertShare(t.CumulativeProbability(x), draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomIsHalfWay_MatchesWorkedExample()
    {
        // u = 1/2 gives a squared radius of 2 * ((1/2)^(-2/2) - 1) = 2, and half a turn points to the left
        Assert.Equal(-Math.Sqrt(2), new StudentT(2).Sample(new FixedRandom(0.5)), tolerance: 1e-14);

        // 10 + 3 times that
        Assert.Equal(10 - 3 * Math.Sqrt(2), new StudentT(2, 10, 3).Sample(new FixedRandom(0.5)), precision: 13);
    }

    [Fact]
    public void Sample_WhenRandomReturnsZero_IsFinite()
    {
        Assert.True(double.IsFinite(new StudentT(4).Sample(new FixedRandom(0))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(0.5)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenDegreesOfFreedomAreBelowOneOrNotFinite_ThrowsArgumentOutOfRangeException(
        double degrees)
    {
        Assert.Throws<ArgumentOutOfRangeException>("degreesOfFreedom", () => new StudentT(degrees));
    }

    [Fact]
    public void Constructor_WhenTheMedianOrTheScaleIsNotValid_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("median", () => new StudentT(4, double.NaN, 1));
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new StudentT(4, 0, 0));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotInsideZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new StudentT(4).Quantile(probability));
    }
}
