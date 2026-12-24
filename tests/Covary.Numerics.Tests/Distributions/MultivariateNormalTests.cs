using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.HardMatrices;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class MultivariateNormalTests
{
    [Fact]
    public void Sample_WhenCovarianceIsZero_ReturnsTheMean()
    {
        var normal = new MultivariateNormal(Vector<double>.From([3, -1]), new Matrix<double>(2, 2));

        Assert.Equal([3, -1], normal.Sample(new Random(1)).AsSpan().ToArray());
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_DividesTheCovarianceByN()
    {
        // the distances from the mean (3, 4) are (-2, -2), (0, 2) and (2, 0). The third column is 0.3, up to rounding
        var fitted = MultivariateNormal.Fit(Matrix<double>.From([[1, 2, 0.3], [3, 6, 0.1 + 0.2], [5, 4, 0.3]]));

        AssertClose([3, 4, 0.3], fitted.Mean, 1e-15);
        AssertClose(
            Matrix<double>.From([[8 / 3.0, 4 / 3.0, 0], [4 / 3.0, 8 / 3.0, 0], [0, 0, 0]]), fitted.Covariance, 1e-15);
        Assert.Equal(0, fitted.Covariance[2, 2]);
    }

    [Fact]
    public void Fit_MakesThePointsMoreLikelyThanOtherSettings()
    {
        var random = new Random(1);
        var normal = new MultivariateNormal(
            Vector<double>.From([5, 0, -1]), Matrix<double>.From([[4, 1.9, 0], [1.9, 1, 1e-3], [0, 1e-3, 1e-4]]));
        var points = Enumerable.Range(0, 1000).Select(_ => normal.Sample(random)).ToArray();
        double LogLikelihood(MultivariateNormal other) => points.Sum(point => other.LogDensity(point));

        var fitted = MultivariateNormal.Fit(Matrix<double>.Create(points.Length, 3, (i, j) => points[i][j]));
        var best = LogLikelihood(fitted);
        Assert.InRange(best - LogLikelihood(normal), 0, 20);

        // with covariance = L * L^T, moving it to L * (I + E) * L^T keeps it symmetric and positive definite for any
        // small symmetric E, and every small move can be written like that
        var lower = Cholesky<double>.Factorize(fitted.Covariance).Lower;
        double Small() => 0.002 * random.NextDouble() - 0.001;
        for (var trial = 0; trial < 100; trial++)
        {
            var move = Matrix<double>.CreateSymmetric(3, (i, j) => (i == j ? 1 : 0) + Small());
            var moved = new MultivariateNormal(
                fitted.Mean + lower * Vector<double>.Create(3, _ => trial % 2 * Small()),
                lower * move * lower.Transpose());

            Assert.True(LogLikelihood(moved) <= best, $"Trial {trial} is more likely");
        }
    }

    [Fact]
    public void Fit_WhenThereAreTooFewPoints_HasNoDensityOrThrows()
    {
        // two points only show how the values vary along the line between them
        var line = MultivariateNormal.Fit(Matrix<double>.From([[0, 0], [2, 4]]));
        var draw = line.Sample(new Random(1));

        Assert.Equal(2 * draw[0], draw[1], 1e-12);
        Assert.Throws<CalculationException>(() => line.LogDensity(draw));

        Assert.Throws<ArgumentException>("points", () => MultivariateNormal.Fit(Matrix<double>.From([[1, 2]])));
        Assert.Throws<CalculationException>(() => MultivariateNormal.Fit(Matrix<double>.From([[1, 2], [1, 2]])));
    }

    [Fact]
    public void Sample_WhenOneValueDeterminesAnother_KeepsThemEqual()
    {
        var normal = new MultivariateNormal(
            new Vector<double>(3),
            Matrix<double>.From([[1, 1, 0.5], [1, 1, 0.5], [0.5, 0.5, 1]]));

        var draw = normal.Sample(new Random(1));

        Assert.NotEqual(0, draw[0]);
        Assert.Equal(draw[0], draw[1], precision: 12);
        Assert.NotEqual(draw[0], draw[2], precision: 12);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCovariance()
    {
        const int Count = 100_000;
        double[] mean = [1, -2, 0];
        var covariance = Matrix<double>.From([[2, 2, 0], [2, 4, -1], [0, -1, 3]]);
        var normal = new MultivariateNormal(Vector<double>.From(mean), covariance);
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => normal.Sample(random)).ToArray();

        AssertMeanAndCovariance(Vector<double>.From(mean), covariance, draws);
    }

    [Fact]
    public void LogDensity_WhenGivenWorkedExample_ReturnsExpectedValue()
    {
        // [4, 2; 2, 10] = L * L^T with L = [2, 0; 1, 3], so (2, 1) from the mean is L * (1, 0)
        // that is one standard deviation in one direction, and L stretches areas by 2 * 3 = 6
        var normal = new MultivariateNormal(
            Vector<double>.From([1, -2]), Matrix<double>.From([[4, 2], [2, 10]]));

        var expected = -0.5 - Math.Log(2 * Math.PI) - Math.Log(6);
        Assert.Equal(expected, normal.LogDensity(Vector<double>.From([3, -1])), precision: 14);
    }

    [Theory]
    [InlineData(0.5, 1)]
    [InlineData(-3, 4)]
    [InlineData(100, -100)] // the density rounds to 0
    public void LogDensity_WhenValuesVaryTogether_IsTheFirstTimesTheSecondGivenTheFirst(double x, double y)
    {
        var normal = new MultivariateNormal(
            Vector<double>.From([1, -2]), Matrix<double>.From([[4, 3], [3, 5]]));

        // once x is known, y has a mean of -2 + 3/4 * (x - 1) and a variance of 5 - 3^2 / 4 = 2.75
        // probabilities multiply, so their logs add up
        var expected = Normal.FromVariance(1, 4).LogDensity(x)
            + Normal.FromVariance(-2 + 0.75 * (x - 1), 2.75).LogDensity(y);

        Assert.Equal(expected, normal.LogDensity(Vector<double>.From([x, y])), 1e-13 * Math.Abs(expected));
    }

    [Fact]
    public void LogDensity_WhenUnitsDiffer_MatchesSeparateNormals()
    {
        // independent values, with deviations of 1e-6, 1 and 1e6
        var independent = new MultivariateNormal(
            new Vector<double>(3), Matrix<double>.From([[1e-12, 0, 0], [0, 1, 0], [0, 0, 1e12]]));
        var expected = Normal.FromVariance(0, 1e-12).LogDensity(2e-6)
            + Normal.FromVariance(0, 1).LogDensity(-1)
            + Normal.FromVariance(0, 1e12).LogDensity(3e6);

        Assert.Equal(expected, independent.LogDensity(Vector<double>.From([2e-6, -1, 3e6])), precision: 12);

        // with deviations of 1e-6 and 1e6 and a correlation of 0.8, the covariance is 0.8
        // once x is 1e-6, y has a mean of 0.8 / 1e-12 * 1e-6 = 8e5 and a variance of 1e12 * (1 - 0.8^2)
        var correlated = new MultivariateNormal(
            new Vector<double>(2), Matrix<double>.From([[1e-12, 0.8], [0.8, 1e12]]));
        expected = Normal.FromVariance(0, 1e-12).LogDensity(1e-6) + Normal.FromVariance(8e5, 0.36e12).LogDensity(-1e6);

        Assert.Equal(expected, correlated.LogDensity(Vector<double>.From([1e-6, -1e6])), precision: 12);
    }

    [Fact]
    public void LogDensity_WhenAValueIsFixedOrDeterminedByAnother_ThrowsCalculationException()
    {
        var x = new Vector<double>(2);

        // an ordinary Cholesky accepts the last one, where only rounding separates the two values
        const double R = 1 - 1e-14;
        double[][][] covariances = [[[1, 0], [0, 0]], [[1, 1], [1, 1]], [[1, R], [R, 1]]];

        foreach (var covariance in covariances)
        {
            var normal = new MultivariateNormal(x, Matrix<double>.From(covariance));
            var error = Assert.Throws<CalculationException>(() => normal.LogDensity(x));
            Assert.Contains("covariance is singular", error.Message);
        }
    }

    [Fact]
    public void LogDensity_WhenXIsTheWrongLengthOrNotFinite_ThrowsArgumentException()
    {
        var normal = new MultivariateNormal(new Vector<double>(2), Matrix<double>.Identity(2));

        Assert.Throws<ArgumentException>("x", () => normal.LogDensity(new Vector<double>(3)));

        var error = Assert.Throws<ArgumentException>(
            "x", () => normal.LogDensity(Vector<double>.From([0, double.NaN])));
        Assert.Contains("x[1]", error.Message);
    }

    [Fact]
    public void Sample_WhenUnitsDiffer_KeepsEachVarianceAndTheCorrelation()
    {
        // a pressure in pascals with a deviation of 1e5, and a fraction with one of root(1e-3) = 0.03
        // with a correlation of 0.5, the covariance is 0.5 * root(1e10 * 1e-3)
        const int Count = 20_000;
        var c = 0.5 * Math.Sqrt(1e7);
        var normal = new MultivariateNormal(new Vector<double>(2), Matrix<double>.From([[1e10, c], [c, 1e-3]]));
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => normal.Sample(random)).ToArray();
        double[] pressure = [.. draws.Select(draw => draw[0])];
        double[] fraction = [.. draws.Select(draw => draw[1])];

        // a variance v estimated from n normal draws has a variance of 2 * v^2 / n, and a correlation r has
        // about (1 - r^2)^2 / n
        AssertMean(1e10, pressure.SampleVariance(), 2 * 1e10 * 1e10, Count);
        AssertMean(1e-3, fraction.SampleVariance(), 2 * 1e-3 * 1e-3, Count);
        AssertMean(0.5, pressure.Correlation(fraction), 0.75 * 0.75, Count);
    }

    [Fact]
    public void Sample_WhenValuesAreAlmostEqual_KeepsTheDifference()
    {
        // the difference has a variance of 1 + 1 - 2 * r = 2e-10, so it is about 1e-5
        // that share of the variance is small, but far more than rounding, so it must not be ignored
        const double R = 1 - 1e-10;
        var normal = new MultivariateNormal(new Vector<double>(2), Matrix<double>.From([[1, R], [R, 1]]));

        var draw = normal.Sample(new Random(1));

        Assert.NotEqual(draw[0], draw[1], precision: 7);
    }

    [Fact]
    public void Sample_WhenOneVarianceIsZero_FixesOnlyThatValue()
    {
        var normal = new MultivariateNormal(
            Vector<double>.From([1, 2, 3]),
            Matrix<double>.From([[1e14, 0, 0], [0, 0, 0], [0, 0, 1e-10]]));

        var draw = normal.Sample(new Random(1));

        Assert.NotEqual(1, draw[0]);
        Assert.Equal(2, draw[1]);
        Assert.NotEqual(3, draw[2]);
    }

    [Fact]
    public void MeanAndCovariance_WhenInputsOrResultsAreChanged_StayTheSame()
    {
        var mean = Vector<double>.From([1, 2]);
        var covariance = Matrix<double>.From([[2, 1], [1, 3]]);
        var normal = new MultivariateNormal(mean, covariance);
        var draw = normal.Sample(new Random(1));

        mean[1] = 99;
        covariance[1, 0] = 99;
        normal.Mean[1] = 99;
        normal.Covariance[1, 0] = 99;

        Assert.Equal([1, 2], normal.Mean.AsSpan().ToArray());
        AssertRows(normal.Covariance, [2, 1], [1, 3]);
        Assert.Equal(draw.AsSpan().ToArray(), normal.Sample(new Random(1)).AsSpan().ToArray());
    }

    [Fact]
    public void Constructor_WhenGridIsDense_AllowsForRounding()
    {
        // 50 points on [0, 5]. Neighbouring rows are almost the same, so what is left ends up as rounding error
        var mean = new Vector<double>(50);
        var covariance = Matrix<double>.Create(50, 50, (i, j) =>
        {
            var d = 5.0 * (i - j) / 49;
            return Math.Exp(-d * d / 2);
        });

        Assert.Throws<CalculationException>(() => PivotedCholesky<double>.Factorize(covariance, tolerance: 0));
        Assert.Equal(50, new MultivariateNormal(mean, covariance).Mean.Length);
    }

    [Fact]
    public void FromSubtraction_WhenRoundingLeftANegativeVariance_AllowsWhatTheConstructorRefuses()
    {
        // two variances of 1 have been reduced to 1e-6 and 0, leaving a rounding error of -1e-16 on the second
        // on its own that is a negative variance, but it is only 1e-16 of the 1 that was there before
        var mean = new Vector<double>(2);
        var covariance = Matrix<double>.From([[1e-6, 0], [0, -1e-16]]);

        var error = Assert.Throws<CalculationException>(() => new MultivariateNormal(mean, covariance));
        var normal = MultivariateNormal.FromSubtraction(mean, covariance, variancesBefore: [1, 1]);

        Assert.Contains("to MultivariateNormal.FromSubtraction", error.Message);
        Assert.Equal(0, normal.Sample(new Random(1))[1]);
    }

    [Theory]
    [InlineData(0)] // nothing can be left of a variance of 0, but the covariance has 1
    [InlineData(-1)]
    public void FromSubtraction_WhenAVarianceBeforeIsNotAboveZero_ThrowsNamingTheValue(double before)
    {
        var error = Assert.Throws<CalculationException>(
            () => MultivariateNormal.FromSubtraction([0, 0], Matrix<double>.Identity(2), [1, before]));

        Assert.Contains($"value 1 has a variance of {before}", error.Message);
    }

    [Fact]
    public void FromSubtraction_WhenVariancesBeforeAreInvalid_SaysWhatIsWrong()
    {
        var tooFew = AssertRefused([1]);
        var none = AssertRefused([]);
        var notFinite = AssertRefused([1, double.NaN]);

        Assert.Contains("Expected 2 variances, but got 1", tooFew.Message);
        Assert.Contains("Expected 2 variances, but got 0", none.Message);
        Assert.Contains("variancesBefore[1]", notFinite.Message);

        // the constructor is for a covariance without them, so a list that was left empty here is a mistake
        Assert.Throws<ArgumentException>(
            "variancesBefore", () => MultivariateNormal.FromSubtraction([0, 0], Matrix<double>.Identity(2), []));

        static ArgumentException AssertRefused(double[] variances) => Assert.Throws<ArgumentException>(
            "variancesBefore",
            () => MultivariateNormal.FromSubtraction([0, 0], Matrix<double>.Identity(2), variances));
    }

    [Fact]
    public void Constructor_WhenRoundingMakesEntriesDiffer_AcceptsThem()
    {
        // 1e-6 is about 1e-16 of the variances, so it is only rounding
        var covariance = Matrix<double>.From([[1e10, 5e9], [5e9 + 1e-6, 1e10]]);

        Assert.Equal(2, new MultivariateNormal(new Vector<double>(2), covariance).Mean.Length);
    }

    [Fact]
    public void LogDensity_WhenASubtractionLeavesTheHalvesFarApart_UsesTheirMean()
    {
        // both variances were 1 before a subtraction left 1e-10, so an entry can be wrong by 1e-12
        var covariance = Matrix<double>.From([[1e-10, 8e-13], [0, 1e-10]]);

        var normal = MultivariateNormal.FromSubtraction([0, 0], covariance, [1, 1]);

        // the correlation is 0.004, and at the mean the density is 1 / (2 * pi * variance * root(1 - 0.004^2))
        AssertRows(normal.Covariance, [1e-10, 4e-13], [4e-13, 1e-10]);
        var expected = -Math.Log(2 * Math.PI * 1e-10 * Math.Sqrt(1 - 0.004 * 0.004));
        Assert.Equal(expected, normal.LogDensity(new Vector<double>(2)), 1e-12);
    }

    [Fact]
    public void FromSubtraction_WhenTheHalvesDifferByMoreThanItsRounding_Throws()
    {
        // up to 1e-12 of the variances before
        var covariance = Matrix<double>.From([[1e-10, 1.2e-12], [0, 1e-10]]);

        Assert.Throws<ArgumentException>(
            "covariance", () => MultivariateNormal.FromSubtraction([0, 0], covariance, [1, 1]));
    }

    [Fact]
    public void Constructor_WhenGivenInverses_TakesTheMeanOfTheHalves()
    {
        for (var seed = 0; seed < 100; seed++)
        {
            var random = new Random(seed);
            var covariance = InverseByLu(CovarianceWithCondition(Math.Pow(10, 1 + seed % 7), 2 + seed % 9, random));
            var x = Vector<double>.Create(covariance.Rows, i => random.NextDouble() * Math.Sqrt(covariance[i, i]));
            var mean = new double[x.Length];

            var normal = new MultivariateNormal(mean, covariance);
            var transposed = new MultivariateNormal(mean, covariance.Transpose());

            Assert.Equal(normal.LogDensity(x), transposed.LogDensity(x));
            Assert.Equal(normal.Sample(new Random(1)).ToArray(), transposed.Sample(new Random(1)).ToArray());
            AssertClose((covariance + covariance.Transpose()) / 2, normal.Covariance, 0);
        }
    }

    [Theory]
    [InlineData(1.4e-8, true)]
    [InlineData(1.6e-8, false)]
    [InlineData(-1.6e-8, false)]
    public void Constructor_WhenTheHalvesDiffer_OnlyAcceptsWhatAnInverseCanLose(double difference, bool expected)
    {
        // the limit is a share of the two deviations, 1e5 and 1e-5 here, whose product is 1
        var covariance = Matrix<double>.From([[1e10, 0.5 + difference], [0.5, 1e-10]]);

        var error = Record.Exception(() => new MultivariateNormal([0, 0], covariance));

        if (expected) Assert.Null(error);
        else Assert.Contains("pass the mean", Assert.IsType<ArgumentException>(error).Message);
    }

    [Fact]
    public void Constructor_WhenCovarianceIsNotSymmetric_ShowsTheEntriesItWasGiven()
    {
        var covariance = Matrix<double>.From([[4, 1], [2, 9]]);

        var error = Assert.Throws<ArgumentException>(
            "covariance", () => new MultivariateNormal(new Vector<double>(2), covariance));

        Assert.Contains("entry (1, 0) is 2, but (0, 1) is 1", error.Message);
    }

    // each fault is far smaller than the variance of 1e10 beside it, but the two have different units
    [Theory]
    [InlineData(4e3, 1e-3)] // a correlation of 4e3 / root(1e10 * 1e-3) = 1.26
    [InlineData(0, -1e-3)] // a negative variance
    [InlineData(1e-2, 0)] // a value that is fixed, but still varies with the other
    public void Constructor_WhenUnitsDiffer_StillRefusesWhatIsNotACovariance(double covariance, double variance)
    {
        var matrix = Matrix<double>.From([[1e10, covariance], [covariance, variance]]);

        Assert.Throws<CalculationException>(() => new MultivariateNormal(new Vector<double>(2), matrix));
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    [InlineData(3, 3)]
    public void Constructor_WhenCovarianceIsTheWrongSize_ThrowsArgumentException(int rows, int columns)
    {
        var mean = new Vector<double>(2);

        Assert.Throws<ArgumentException>(
            "covariance", () => new MultivariateNormal(mean, new Matrix<double>(rows, columns)));
    }

    [Fact]
    public void Constructor_WhenMeanIsNotFinite_NamesItsPosition()
    {
        var mean = Vector<double>.From([0, double.NaN]);

        var error = Assert.Throws<ArgumentException>(
            "mean", () => new MultivariateNormal(mean, Matrix<double>.Identity(2)));

        Assert.Contains("mean[1]", error.Message);
    }

    // a value is divided by the root of its variance, so a bad variance must be found before that root is taken
    [Fact]
    public void Constructor_WhenVarianceIsNegative_BlamesTheCovariance()
    {
        var error = Assert.Throws<CalculationException>(
            () => new MultivariateNormal(new Vector<double>(1), Matrix<double>.From([[-1]])));

        Assert.Contains("not a covariance", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenVarianceIsNotFinite_BlamesTheCovariance(double variance)
    {
        var covariance = Matrix<double>.From([[variance]]);

        var error = Assert.Throws<ArgumentException>(
            "covariance", () => new MultivariateNormal(new Vector<double>(1), covariance));

        Assert.Contains("(0, 0)", error.Message);
    }
}
