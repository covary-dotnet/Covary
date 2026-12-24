using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.HardMatrices;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class WishartTests
{
    private static readonly Matrix<double> Scale = Matrix<double>.From([[4, 2, 0], [2, 10, 3], [0, 3, 5]]);

    [Fact]
    public void Members_WhenTheScaleIsTheIdentity_MatchHandWorkedValues()
    {
        var wishart = new Wishart(3, Matrix<double>.Identity(2));

        // for 2 rows, density = det(x)^((v - 3) / 2) * exp(-trace(x) / 2) / (2^v * det(scale)^(v / 2) * g), where
        // g = root(pi) * gamma(v / 2) * gamma((v - 1) / 2), which is pi / 2 for v = 3
        Assert.Equal(-1 - Math.Log(4 * Math.PI), wishart.LogDensity(Matrix<double>.Identity(2)), 1e-14);
        AssertRows(wishart.Mean, [3, 0], [0, 3]);
    }

    [Fact]
    public void LogDensity_WhenThereIsOneRow_IsThatOfAScaledChiSquared()
    {
        // x = 2 * y, and stretching y by 2 divides its density by 2
        var expected = new ChiSquared(0.5).LogDensity(1.5) - Math.Log(2);

        var wishart = new Wishart(0.5, Matrix<double>.From([[2]]));
        Assert.Equal(expected, wishart.LogDensity(Matrix<double>.From([[3]])), 1e-14);
    }

    [Fact]
    public void LogDensity_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, to 60 digits. SciPy agrees on the first two
        var x = Matrix<double>.From([[9, 1, 2], [1, 30, -4], [2, -4, 20]]);
        Assert.Equal(-31.6861166332314695, new Wishart(2.001, Scale).LogDensity(x), 1e-13);
        Assert.Equal(-21.4272895945357416, new Wishart(5.5, Scale).LogDensity(x), 1e-13);

        var many = 1e6 * Scale;
        many[0, 0] += 3000;
        Assert.Equal(-58.1235174706029108, new Wishart(1e6, Scale).LogDensity(many), 1e-9);

        // a correlation of 1 - 2^-30, which leaves about 6 digits
        var r = 1 - Math.Pow(2, -30);
        var nearlySingular = Matrix<double>.From([[1, r], [r, 1]]);
        var y = Matrix<double>.From([[5, 5], [5, 5 + Math.Pow(2, -28)]]);
        Assert.Equal(24.3967019162986224, new Wishart(6, nearlySingular).LogDensity(y), 1e-5);
    }

    [Fact]
    public void LogDensity_WhenThereAreManyRows_AgreesWithHighPrecisionValues()
    {
        // from mpmath, to 60 digits
        var scale = Matrix<double>.CreateSymmetric(60, (i, j) => 1 + Math.Min(i, j));
        var x = Matrix<double>.CreateSymmetric(60, (i, j) => i == j ? 200 : 100);

        Assert.Equal(-9563.37130953461944, new Wishart(75.5, scale).LogDensity(x), 1e-9);
        Assert.Equal(-24738.2632288057583, new InverseWishart(75.5, scale).LogDensity(x), 1e-9);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void LogDensity_WhenTheUnitsChange_OnlyMovesByTheStretch(double unit)
    {
        // each of the 6 entries on and below the diagonal is multiplied by the unit
        var expected = new Wishart(5.5, Scale).LogDensity(2 * Scale) - 6 * Math.Log(unit);

        Assert.Equal(expected, new Wishart(5.5, unit * Scale).LogDensity(2 * unit * Scale), 1e-11);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheMeanAndVarianceOfEveryEntry()
    {
        const int Count = 20_000;
        var wishart = new Wishart(6.5, Scale);
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => wishart.Sample(random)).ToArray();

        for (var i = 0; i < 3; i++)
        {
            for (var j = 0; j < 3; j++)
            {
                // of v products of two normal values with a covariance of s_{i,j}
                var mean = 6.5 * Scale[i, j];
                var variance = 6.5 * (Scale[i, j] * Scale[i, j] + Scale[i, i] * Scale[j, j]);
                AssertMean(mean, draws.Average(draw => draw[i, j]), variance, Count);

                // for light tails, as for normal values, the squared distance has a variance of 2 * variance^2
                // those of a gamma with the shape 6.5 / 2 are heavier, by 6 / shape
                AssertMean(
                    variance,
                    draws.Average(draw => (draw[i, j] - mean) * (draw[i, j] - mean)),
                    (2 + 12 / 6.5) * variance * variance,
                    Count);
            }
        }
    }

    [Fact]
    public void Sample_HasTheSpreadOfTheCovarianceOfASample()
    {
        // two numbers that use every entry: 1 / (x^-1)_{0,0} is what the others leave of the first value, which is a
        // ChiSquared(v - 2) divided by (scale^-1)_{0,0}, and x_{2,2} is a ChiSquared(v) times scale_{2,2}
        const int Count = 500;
        var random = new Random(1);
        var wishart = new Wishart(7, Scale);
        var left = 1 / Cholesky<double>.Factorize(Scale).Inverse()[0, 0];

        var draws = Enumerable.Range(0, Count).Select(_ => wishart.Sample(random)).ToArray();
        double[] first = [.. draws.Select(x => 1 / Cholesky<double>.Factorize(x).Inverse()[0, 0] / left)];
        double[] last = [.. draws.Select(x => x[2, 2] / Scale[2, 2])];

        AssertComesFrom(new ChiSquared(5), first);
        AssertComesFrom(new ChiSquared(7), last);
    }

    [Fact]
    public void Sample_WhenThereAreManyRows_IsSymmetricAndNearTheMean()
    {
        // with 1e8 degrees of freedom, each entry has a relative error of about 1e-4
        var scale = Matrix<double>.CreateSymmetric(100, (i, j) => i == j ? 2 : 1);

        var draw = new Wishart(1e8, scale).Sample(new Random(1));

        AssertClose(scale, draw / 1e8, 2e-3);
        AssertRows(draw, [.. Enumerable.Range(0, 100).Select(j => draw.Column(j).ToArray())]);
    }

    [Fact]
    public void Mean_WhenTheScaleChangesLater_StaysTheSame()
    {
        var scale = Matrix<double>.Identity(2);
        var wishart = new Wishart(3, scale);
        var inverse = new InverseWishart(5, scale);

        scale[0, 0] = 100;
        wishart.Mean[0, 0] = 100;
        inverse.Mean[0, 0] = 100;

        Assert.Equal(3, wishart.Mean[0, 0]);
        Assert.Equal(1 / 2.0, inverse.Mean[0, 0]); // scale / (5 - 2 - 1)
    }

    [Theory]
    [InlineData(2)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenThereAreTooFewDegreesOfFreedom_ThrowsArgumentOutOfRangeException(double degrees)
    {
        Assert.Throws<ArgumentOutOfRangeException>("degreesOfFreedom", () => new Wishart(degrees, Scale));
        Assert.Throws<ArgumentOutOfRangeException>("degreesOfFreedom", () => new InverseWishart(degrees, Scale));
    }

    [Fact]
    public void Constructor_WhenTheScaleIsNotACovariance_Throws()
    {
        var notSymmetric = Matrix<double>.From([[1, 0.5], [0, 1]]);
        Assert.Throws<ArgumentException>("scale", () => new Wishart(3, notSymmetric));
        Assert.Throws<ArgumentException>("scale", () => new InverseWishart(3, notSymmetric));

        var singular = Matrix<double>.From([[1, 1], [1, 1]]);
        Assert.Throws<CalculationException>(() => new Wishart(3, singular));
        Assert.Throws<CalculationException>(() => new InverseWishart(3, singular));
    }

    [Fact]
    public void ConstructorAndLogDensity_WhenRoundingMakesTheHalvesDiffer_TakeTheirMean()
    {
        for (var seed = 0; seed < 50; seed++)
        {
            var random = new Random(seed);
            var size = 2 + seed % 5;
            var a = InverseByLu(CovarianceWithCondition(1e6, size, random));
            var other = CovarianceWithCondition(10, size, random);
            var mean = (a + a.Transpose()) / 2;

            Assert.Equal(new Wishart(9, mean).LogDensity(other), new Wishart(9, a).LogDensity(other));
            Assert.Equal(new Wishart(9, other).LogDensity(mean), new Wishart(9, other).LogDensity(a));
            Assert.Equal(new InverseWishart(9, mean).LogDensity(other), new InverseWishart(9, a).LogDensity(other));
            Assert.Equal(new InverseWishart(9, other).LogDensity(mean), new InverseWishart(9, other).LogDensity(a));
            AssertClose(9 * mean, new Wishart(9, a).Mean, 0);
            AssertClose(mean / (9 - size - 1), new InverseWishart(9, a).Mean, 0);
        }
    }

    [Fact]
    public void ConstructorAndLogDensity_WhenTheHalvesDifferByMoreThanRounding_Throw()
    {
        var a = Matrix<double>.From([[1, 0.5 + 1e-7], [0.5, 1]]);
        var identity = Matrix<double>.Identity(2);

        Assert.Throws<ArgumentException>("scale", () => new Wishart(3, a));
        Assert.Throws<ArgumentException>("scale", () => new InverseWishart(3, a));
        Assert.Throws<ArgumentException>("x", () => new Wishart(3, identity).LogDensity(a));
        Assert.Throws<ArgumentException>("x", () => new InverseWishart(3, identity).LogDensity(a));
    }

    [Fact]
    public void ConstructorAndLogDensity_WhenRoundingHidesASingularMatrix_Throw()
    {
        // the second value is always 5 times the first, but rounding leaves it 4e-16 of its own
        var singular = Matrix<double>.From([[0.07, 0.35], [0.35, 1.75]]);

        var error = Assert.Throws<CalculationException>(() => new Wishart(3, singular));
        Assert.Contains("a value that the others determine", error.Message);
        Assert.Throws<CalculationException>(() => new InverseWishart(3, singular));

        Assert.Throws<CalculationException>(() => new Wishart(3, Matrix<double>.Identity(2)).LogDensity(singular));
        Assert.Throws<CalculationException>(
            () => new InverseWishart(3, Matrix<double>.Identity(2)).LogDensity(singular));
    }

    [Fact]
    public void LogDensity_WhenXIsNotACovarianceOfThisSize_Throws()
    {
        var wishart = new Wishart(3, Matrix<double>.Identity(2));
        var inverse = new InverseWishart(3, Matrix<double>.Identity(2));
        var notSymmetric = Matrix<double>.From([[1, 0.5], [0, 1]]);
        var negative = Matrix<double>.From([[1, 0], [0, -1]]);

        Assert.Throws<ArgumentException>("x", () => wishart.LogDensity(Scale));
        Assert.Throws<ArgumentException>("x", () => inverse.LogDensity(Scale));
        Assert.Throws<ArgumentException>("x", () => wishart.LogDensity(notSymmetric));
        Assert.Throws<ArgumentException>("x", () => inverse.LogDensity(notSymmetric));
        Assert.Throws<CalculationException>(() => wishart.LogDensity(negative));
        Assert.Throws<CalculationException>(() => inverse.LogDensity(negative));
    }
}
