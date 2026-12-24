using Covary.Numerics.Arithmetic;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using Covary.Numerics.Tests.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class LinearRegressionTests
{
    [Fact]
    public void Fit_WhenGivenWorkedExample_FindsTheLineAndTheNoise()
    {
        // the means are x = 1 and y = 3
        // slope     = sum((x - 1) * (y - 3)) / sum((x - 1)^2) = (2 + 0 + 3) / (1 + 0 + 1) = 2.5
        // intercept = 3 - 2.5 * 1 = 0.5
        var fit = WorkedExample();

        Assert.Equal(0.5, fit.Intercept, 1e-14);
        AssertClose([2.5], fit.Slopes, 1e-14);

        // the line gives 0.5, 3 and 5.5, where y is 1, 2 and 6
        Assert.Equal(5.5, fit.Predict(2), 1e-14);
        AssertClose([0.5, -1, 0.5], fit.Residuals, 1e-14);

        // the squares of the residuals add up to 1.5, and 3 points less 2 leaves 1 degree of freedom
        Assert.Equal(1, fit.DegreesOfFreedom);
        Assert.Equal(Math.Sqrt(1.5), fit.ResidualStandardDeviation, 1e-14);

        // the squared distances of y from its mean add up to 4 + 1 + 9 = 14
        Assert.Equal(1 - 1.5 / 14, fit.RSquared, 1e-14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(200)]
    [InlineData(2000)] // years
    public void Fit_WhenPowersOfAYearAreInputs_MatchesExactFractions(double start)
    {
        // y = 1 + x + x^2 + x^3, in whole numbers, and then with noise. The three inputs are almost dependent, and at
        // the year 2000 the intercept is a ten-billionth of y
        var random = new Random(1);
        var powers = Matrix<double>.Create(25, 3, (i, j) => Math.Pow(start + i, j + 1));
        var withOnes = Matrix<double>.Create(25, 4, (i, j) => Math.Pow(start + i, j));
        foreach (var noise in new[] { 0, 1e-3, 1, 1e3 })
        {
            var y = Vector<double>.Create(
                25, i => withOnes.Row(i).ToArray().Sum() + noise * (random.NextDouble() - 0.5));

            var line = LinearRegression.Fit(powers, y);

            var exact = new NormalEquations(withOnes, y).Solve()!;
            double[] found = [line.Intercept, .. line.Slopes.ToArray()];
            for (var j = 0; j < 4; j++) Assert.Equal(1, found[j] / exact[j].ToDouble(), 1e-4);
            if (noise == 0) continue;

            // the residuals and the size of the noise belong to these coefficients. y holds 1e-6 of rounding
            var misses = Enumerable.Range(0, 25).Select(i => ((Fraction)y[i] - Enumerable.Range(0, 4)
                .Aggregate((Fraction)0, (sum, j) => sum + (Fraction)withOnes[i, j] * exact[j])).ToDouble()).ToArray();
            AssertClose(misses, line.Residuals, 1e-5);
            Assert.Equal(Math.Sqrt(misses.Sum(miss => miss * miss) / 21), line.ResidualStandardDeviation, 1e-5);
        }
    }

    [Fact]
    public void Fit_WhenPointsHaveErrorsAndTheLineIsExact_FindsTheInterceptOfAFarCubic()
    {
        // every point is on the curve, so its error cannot move it
        var powers = Matrix<double>.Create(25, 3, (i, j) => Math.Pow(2000 + i, j + 1));
        double[] y = [.. Enumerable.Range(0, 25).Select(i => 1 + powers.Row(i).ToArray().Sum())];
        double[] errors = [.. Enumerable.Range(0, 25).Select(i => (double)(1 << i % 4))];

        Assert.Equal(1, LinearRegression.Fit(powers, y, errors).Intercept, 1e-3);
    }

    [Fact]
    public void StandardErrors_WhenGivenWorkedExample_AreSmallestAtTheMean()
    {
        var fit = WorkedExample();

        // the variance of the noise is 1.5, and sum((x - 1)^2) = 2, so the slope has variance 1.5 / 2
        Assert.Equal(Math.Sqrt(0.75), fit.StandardErrorOfSlope(0), 1e-14);

        // at the mean only 1.5 / 3 is left, and one away from it the slope adds 0.75 * 1^2
        Assert.Equal(Math.Sqrt(0.5), fit.StandardErrorAt(1), 1e-14);
        Assert.Equal(Math.Sqrt(1.25), fit.StandardErrorAt(0), 1e-14);
        Assert.Equal(Math.Sqrt(1.25), fit.StandardErrorAt(2), 1e-14);
    }

    [Fact]
    public void Intervals_WhenGivenWorkedExample_ReachTheExpectedEnds()
    {
        var fit = WorkedExample();

        // with 1 degree of freedom, the middle half of StudentT runs from -tan(pi / 4) = -1 to 1
        // so each 50% interval reaches exactly one standard error to each side
        var slope = fit.ConfidenceIntervalForSlope(0, 0.5);
        Assert.Equal(2.5 - Math.Sqrt(0.75), slope.Lower, 1e-12);
        Assert.Equal(2.5 + Math.Sqrt(0.75), slope.Upper, 1e-12);
        Assert.Equal(0.5, slope.Confidence);

        var line = fit.ConfidenceIntervalAt(1, 0.5);
        Assert.Equal(3 - Math.Sqrt(0.5), line.Lower, 1e-12);
        Assert.Equal(3 + Math.Sqrt(0.5), line.Upper, 1e-12);

        // a new y brings noise of its own, with variance 1.5, so 0.5 becomes 2
        var next = fit.PredictionIntervalAt(1, 0.5);
        Assert.Equal(3 - Math.Sqrt(2), next.Lower, 1e-12);
        Assert.Equal(3 + Math.Sqrt(2), next.Upper, 1e-12);
        Assert.Equal(0.5, next.Probability);
    }

    [Fact]
    public void Intervals_WhenTheLinePassesThroughEveryPoint_ThrowWherePredictDoesNot()
    {
        // y = 2 * x + 0.1
        var fit = LinearRegression.Fit([1, 2, 3], [2.1, 4.1, 6.1]);

        Assert.Throws<CalculationException>(() => fit.ConfidenceIntervalForSlope(0, 0.95));
        Assert.Throws<CalculationException>(() => fit.ConfidenceIntervalAt(100, 0.95));
        Assert.Throws<CalculationException>(() => fit.PredictionIntervalAt(100, 0.95));
        Assert.Equal(200.1, fit.Predict(100), 1e-12);
        AssertClose([2], fit.Slopes, 1e-14);
    }

    [Fact]
    public void Intervals_WhenTheNoiseIsTiny_HaveItsWidth()
    {
        // the worked example with a billionth of its noise, around the line 2 * x + 1000
        var fit = LinearRegression.Fit([0, 1, 2], [1000 + 1e-9, 1002 + 2e-9, 1004 + 6e-9]);

        var slope = fit.ConfidenceIntervalForSlope(0, 0.5);
        var line = fit.ConfidenceIntervalAt(1, 0.5);
        var next = fit.PredictionIntervalAt(1, 0.5);

        Assert.Equal(2e-9 * Math.Sqrt(0.75), slope.Upper - slope.Lower, 1e-12);
        Assert.Equal(2e-9 * Math.Sqrt(0.5), line.Upper - line.Lower, 1e-12);
        Assert.Equal(2e-9 * Math.Sqrt(2), next.Upper - next.Lower, 1e-12);
    }

    [Fact]
    public void Results_WhenSlopesAndResidualsAreChanged_StayThoseOfTheFit()
    {
        var fit = WorkedExample();

        fit.Slopes[0] = 100;
        fit.Residuals[0] = 100;

        Assert.Equal(0.5, fit.Intercept, 1e-14);
        Assert.Equal(Math.Sqrt(1.5), fit.ResidualStandardDeviation, 1e-14);
        Assert.Equal(5.5, fit.Predict(2), 1e-14);

        var slope = fit.ConfidenceIntervalForSlope(0, 0.5);
        Assert.Equal(2.5, (slope.Lower + slope.Upper) / 2, 1e-12);
    }

    [Fact]
    public void Fit_WhenGivenTheLongleyData_AgreesWithTheCertifiedValues()
    {
        // employment in the US from 1947 to 1962. The six inputs nearly determine each other, so a careless method
        // loses most digits. NIST certifies these answers, worked out with 500 digits:
        // https://www.itl.nist.gov/div898/strd/lls/data/Longley.shtml
        double[] employment =
        [
            60323, 61122, 60171, 61187, 63221, 63639, 64989, 63761,
            66019, 67857, 68169, 66513, 68655, 69564, 69331, 70551
        ];
        var inputs = Matrix<double>.From(
        [
            [83.0, 234289, 2356, 1590, 107608, 1947],
            [88.5, 259426, 2325, 1456, 108632, 1948],
            [88.2, 258054, 3682, 1616, 109773, 1949],
            [89.5, 284599, 3351, 1650, 110929, 1950],
            [96.2, 328975, 2099, 3099, 112075, 1951],
            [98.1, 346999, 1932, 3594, 113270, 1952],
            [99.0, 365385, 1870, 3547, 115094, 1953],
            [100.0, 363112, 3578, 3350, 116219, 1954],
            [101.2, 397469, 2904, 3048, 117388, 1955],
            [104.6, 419180, 2822, 2857, 118734, 1956],
            [108.4, 442769, 2936, 2798, 120445, 1957],
            [110.8, 444546, 4681, 2637, 121950, 1958],
            [112.6, 482704, 3813, 2552, 123366, 1959],
            [114.2, 502601, 3931, 2514, 125368, 1960],
            [115.7, 518173, 4806, 2572, 127852, 1961],
            [116.9, 554894, 4007, 2827, 130081, 1962]
        ]);

        var fit = LinearRegression.Fit(inputs, employment);

        AssertSameDigits(-3482258.63459582, fit.Intercept);
        AssertSameDigits(890420.383607373, fit.StandardErrorAt([0, 0, 0, 0, 0, 0]));

        double[] slopes =
        [
            15.0618722713733, -0.0358191792925910, -2.02022980381683,
            -1.03322686717359, -0.0511041056535807, 1829.15146461355
        ];
        double[] standardErrors =
        [
            84.9149257747669, 0.0334910077722432, 0.488399681651699,
            0.214274163161675, 0.226073200069370, 455.478499142212
        ];
        for (var j = 0; j < slopes.Length; j++)
        {
            AssertSameDigits(slopes[j], fit.Slopes[j]);
            AssertSameDigits(standardErrors[j], fit.StandardErrorOfSlope(j));
        }

        Assert.Equal(9, fit.DegreesOfFreedom);
        AssertSameDigits(304.854073561965, fit.ResidualStandardDeviation);
        AssertSameDigits(0.995479004577296, fit.RSquared);
        AssertSameDigits(330.285339234588, fit.TestSlopes(..).Statistic);

        // not certified: from two fits with exact fractions, one without the first two inputs
        AssertSameDigits(0.803217174055488, fit.TestSlopes(0..2).Statistic);
        AssertSameDigits(0.477561113347725, fit.TestSlopes(0..2).PValue);

        // rounding grows with how nearly the inputs depend on each other, so a few of the 16 digits are lost
        static void AssertSameDigits(double expected, double actual) => Assert.Equal(1, actual / expected, 1e-10);
    }

    [Fact]
    public void Fit_WhenGivenTheFilipData_AgreesWithTheCertifiedValues()
    {
        // one of the hardest regressions that NIST certifies: a curve of degree 10, whose powers of x nearly determine
        // each other
        // https://www.itl.nist.gov/div898/strd/lls/data/Filip.shtml
        double[] x =
        [
            -6.860120914, -4.324130045, -4.358625055, -4.358426747, -6.955852379, -6.661145254, -6.355462942,
            -6.118102026, -7.115148017, -6.815308569, -6.519993057, -6.204119983, -5.853871964, -6.109523091,
            -5.79832982, -5.482672118, -5.171791386, -4.851705903, -4.517126416, -4.143573228, -3.709075441,
            -3.499489089, -6.300769497, -5.953504836, -5.642065153, -5.031376979, -4.680685696, -4.329846955,
            -3.928486195, -8.56735134, -8.363211311, -8.107682739, -7.823908741, -7.522878745, -7.218819279,
            -6.920818754, -6.628932138, -6.323946875, -5.991399828, -8.781464495, -8.663140179, -8.473531488,
            -8.247337057, -7.971428747, -7.676129393, -7.352812702, -7.072065318, -6.774174009, -6.478861916,
            -6.159517513, -6.835647144, -6.53165267, -6.224098421, -5.910094889, -5.598599459, -5.290645224,
            -4.974284616, -4.64454848, -4.290560426, -3.885055584, -3.408378962, -3.13200249, -8.726767166,
            -8.66695597, -8.511026475, -8.165388579, -7.886056648, -7.588043762, -7.283412422, -6.995678626,
            -6.691862621, -6.392544977, -6.067374056, -6.684029655, -6.378719832, -6.065855188, -5.752272167,
            -5.132414673, -4.811352704, -4.098269308, -3.66174277, -3.2644011
        ];
        double[] y =
        [
            0.8116, 0.9072, 0.9052, 0.9039, 0.8053, 0.8377, 0.8667, 0.8809, 0.7975, 0.8162, 0.8515, 0.8766, 0.8885,
            0.8859, 0.8959, 0.8913, 0.8959, 0.8971, 0.9021, 0.909, 0.9139, 0.9199, 0.8692, 0.8872, 0.89, 0.891,
            0.8977, 0.9035, 0.9078, 0.7675, 0.7705, 0.7713, 0.7736, 0.7775, 0.7841, 0.7971, 0.8329, 0.8641, 0.8804,
            0.7668, 0.7633, 0.7678, 0.7697, 0.77, 0.7749, 0.7796, 0.7897, 0.8131, 0.8498, 0.8741, 0.8061, 0.846,
            0.8751, 0.8856, 0.8919, 0.8934, 0.894, 0.8957, 0.9047, 0.9129, 0.9209, 0.9219, 0.7739, 0.7681, 0.7665,
            0.7703, 0.7702, 0.7761, 0.7809, 0.7961, 0.8253, 0.8602, 0.8809, 0.8301, 0.8664, 0.8834, 0.8898, 0.8964,
            0.8963, 0.9074, 0.9119, 0.9228
        ];
        double[] expected =
        [
            -1467.48961422980, -2772.17959193342, -2316.37108160893, -1127.97394098372, -354.478233703349,
            -75.1242017393757, -10.8753180355343, -1.06221498588947, -0.0670191154593408, -0.00246781078275479,
            -0.0000402962525080404
        ];

        var fit = LinearRegression.Fit(Matrix<double>.Create(x.Length, 10, (i, j) => Math.Pow(x[i], j + 1)), y);

        // rounding of 1e-16 grows by up to the condition number of the powers, measured from their means and scaled to
        // the same length. That is 4e9. Solving X^T * X squares it, and then no digit is right
        const double Tolerance = 4e9 * 2.2e-16;
        Assert.Equal(1, fit.Intercept / expected[0], Tolerance);
        for (var j = 0; j < 10; j++)
        {
            Assert.Equal(1, fit.Slopes[j] / expected[j + 1], Tolerance);
        }

        Assert.Equal(1, fit.ResidualStandardDeviation / 0.00334801051324544, Tolerance);
        Assert.Equal(1, fit.RSquared / 0.996727416185620, Tolerance);
    }

    [Fact]
    public void StandardErrors_WhenThereAreSeveralInputs_AgreeWithTheTextbookFormula()
    {
        // the textbook has a column of ones in A, and gives the coefficients the covariance s^2 * (A^T * A)^-1
        var inputs = Matrix<double>.Create(30, 3, (i, j) => 5 * Math.Sin(i * (j + 1)) + j);
        var y = Enumerable.Range(0, 30).Select(i => Math.Cos(7 * i)).ToArray();
        var a = Matrix<double>.Create(30, 4, (i, j) => j == 0 ? 1 : inputs[i, j - 1]);
        var inverse = Cholesky<double>.Factorize(a.Transpose() * a).Inverse();

        var fit = LinearRegression.Fit(inputs, y);

        var s = fit.ResidualStandardDeviation;
        for (var j = 0; j < 3; j++)
        {
            Assert.Equal(s * Math.Sqrt(inverse[j + 1, j + 1]), fit.StandardErrorOfSlope(j), 1e-13);
        }

        var point = Vector<double>.From([1, 2, -3, 4]);
        var expected = s * Math.Sqrt(point.Dot(inverse * point));
        Assert.Equal(expected, fit.StandardErrorAt([2, -3, 4]), 1e-13);
    }

    [Fact]
    public void CoefficientCovariance_WhenGivenWorkedExample_HasTheVariancesOnTheDiagonal()
    {
        // the variance of the noise is 1.5, the mean of x is 1, and the squared distances from it add up to 2
        // slope: 1.5 / 2 = 0.75. Intercept: 1.5 * (1/3 + 1^2 / 2) = 1.25
        // a steeper line through the same middle starts lower, so the covariance is negative: -1 * 0.75
        var fit = LinearRegression.Fit([0, 1, 2], [1, 2, 6]);

        AssertClose(Matrix<double>.From([[1.25, -0.75], [-0.75, 0.75]]), fit.CoefficientCovariance(), 1e-14);
    }

    [Fact]
    public void CoefficientCovariance_WhenPointsHaveErrors_AgreesWithTheTextbookFormula()
    {
        // with W = 1 / error^2 on the diagonal, it is s^2 * (A^T * W * A)^-1
        var x = Matrix<double>.Create(30, 3, (i, j) => 5 * Math.Sin(i * (j + 1)) + j);
        var y = Enumerable.Range(0, 30).Select(i => Math.Cos(7 * i)).ToArray();
        var errors = Enumerable.Range(0, 30).Select(i => 0.1 + i % 4).ToArray();
        var a = Matrix<double>.Create(30, 4, (i, j) => (j == 0 ? 1 : x[i, j - 1]) / errors[i]);
        var fit = LinearRegression.Fit(x, y, errors);

        var expected = Cholesky<double>.Factorize(a.Transpose() * a).Inverse() *
            Math.Pow(fit.ResidualStandardDeviation, 2);

        AssertClose(expected, fit.CoefficientCovariance(), 1e-14);
    }

    [Fact]
    public void CoefficientCovariance_WhenTwoSlopesAreAdded_GivesTheErrorOfTheirSum()
    {
        // b0 * x0 + b1 * x1 = b0 * (x0 - x1) + (b0 + b1) * x1, so the sum is a slope in another fit
        var x = Matrix<double>.Create(30, 2, (i, j) => Math.Sin(i * (j + 1)) + 0.1 * i);
        var y = Enumerable.Range(0, 30).Select(i => Math.Cos(7 * i)).ToArray();
        var other = Matrix<double>.Create(30, 2, (i, j) => j == 0 ? x[i, 0] - x[i, 1] : x[i, 1]);

        var c = LinearRegression.Fit(x, y).CoefficientCovariance();

        var expected = LinearRegression.Fit(other, y).StandardErrorOfSlope(1);
        Assert.Equal(expected, Math.Sqrt(c[1, 1] + c[2, 2] + 2 * c[1, 2]), 1e-14);
    }

    [Fact]
    public void Fit_WhenThereAreNoInputs_GivesTheMeanAndItsInterval()
    {
        // without a slope, the closest line is the mean
        double[] y = [1, 3, 8];

        var fit = LinearRegression.Fit(new Matrix<double>(3, 0), y);

        var expected = ConfidenceInterval.ForMean(y, 0.95);
        var actual = fit.ConfidenceIntervalAt([], 0.95);
        Assert.Equal(4, fit.Intercept, 1e-14);
        Assert.Equal(expected.Lower, actual.Lower, 1e-12);
        Assert.Equal(expected.Upper, actual.Upper, 1e-12);
    }

    [Fact]
    public void Fit_WhenGivenPowersOfX_FitsACurve()
    {
        // y = 1 - 2x + 3x^2
        double[] x = [-2, -1, 0, 1, 2];
        var powers = Matrix<double>.Create(x.Length, 2, (i, j) => Math.Pow(x[i], j + 1));

        var fit = LinearRegression.Fit(powers, x.Select(value => 1 - 2 * value + 3 * value * value).ToArray());

        Assert.Equal(1, fit.Intercept, 1e-13);
        AssertClose([-2, 3], fit.Slopes, 1e-13);
        Assert.Equal(22, fit.Predict([3, 9]), 1e-12);
        Assert.Equal(1, fit.RSquared, 1e-14);
    }

    [Fact]
    public void Fit_WhenXIsATimestamp_KeepsTheDigits()
    {
        // y = seconds since a start in 2023. The mean of these three has no exact double
        const double Start = 1.7e9;

        var fit = LinearRegression.Fit([Start, Start + 1, Start + 3], [0, 1, 3]);

        Assert.Equal(1, fit.Slopes[0], 1e-14);
        Assert.Equal(3, fit.Predict(Start + 3), 1e-14);
        AssertClose([0, 0, 0], fit.Residuals, 1e-14);
    }

    [Fact]
    public void Intervals_WhenRepeatedForManySamples_ContainTheTruthAsOftenAsTheySay()
    {
        // the true line is y = 2 + 0.5x, with noise of variance 4
        const int Samples = 3_000;
        double[] x = [0, 1, 2, 5, 9];
        var noise = Normal.FromStandardDeviation(0, 2);
        var random = new Random(1);

        var (slopeHits, lineHits, newPointHits) = (0, 0, 0);
        for (var i = 0; i < Samples; i++)
        {
            var fit = LinearRegression.Fit(x, x.Select(value => 2 + 0.5 * value + noise.Sample(random)).ToArray());

            var slope = fit.ConfidenceIntervalForSlope(0, 0.9);
            if (slope.Lower <= 0.5 && 0.5 <= slope.Upper) slopeHits++;

            // at x = 7 the line is at 5.5
            var line = fit.ConfidenceIntervalAt(7, 0.9);
            if (line.Lower <= 5.5 && 5.5 <= line.Upper) lineHits++;

            var newPoint = 5.5 + noise.Sample(random);
            var next = fit.PredictionIntervalAt(7, 0.9);
            if (next.Lower <= newPoint && newPoint <= next.Upper) newPointHits++;
        }

        AssertShare(0.9, slopeHits, Samples);
        AssertShare(0.9, lineHits, Samples);
        AssertShare(0.9, newPointHits, Samples);
    }

    [Fact]
    public void RSquared_WhenRoundingWouldTakeItBelowZero_IsNotNegative()
    {
        // y = |x| on points that are even around 0, so the line is flat, with digits that have to be rounded
        for (var i = 1; i <= 100; i++)
        {
            var (a, b) = (i / 7.0, i / 3.0);

            var fit = LinearRegression.Fit([-b, -a, a, b], [b, a, a, b]);

            Assert.InRange(fit.RSquared, 0, 1e-14);
        }
    }

    [Theory]
    [InlineData(5, 5, 5)]
    [InlineData(0.3, 0.1 + 0.2, 0.3)] // these differ only by rounding
    public void RSquared_WhenYDoesNotVary_IsNaN(double first, double second, double third)
    {
        var fit = LinearRegression.Fit([1, 2, 3], [first, second, third]);

        Assert.Equal(double.NaN, fit.RSquared);
        Assert.Equal(first, fit.Predict(2), 1e-15);
    }

    [Fact]
    public void RSquared_WhenXSaysNothingAboutY_IsZero()
    {
        // y = x^2 falls as much as it rises, so the closest line is flat
        var fit = LinearRegression.Fit([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]);

        Assert.Equal(0, fit.RSquared, 1e-15);
        Assert.Equal(0, fit.Slopes[0], 1e-15);
    }

    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(1.7e9, 1.7e9, 1.7e9)]
    [InlineData(0.3, 0.1 + 0.2, 0.3)] // these differ only by rounding
    public void Fit_WhenAnInputDoesNotVary_SaysWhichOne(double first, double second, double third)
    {
        var x = Matrix<double>.From([[1, first], [2, second], [4, third], [5, first]]);

        var error = Assert.Throws<CalculationException>(() => LinearRegression.Fit(x, [1, 2, 3, 4]));

        Assert.Contains("Input 1 is the same at every point", error.Message);
    }

    [Fact]
    public void Fit_WhenAnInputIsMadeFromAnother_Throws()
    {
        // body temperature in Celsius and in Fahrenheit, which are only equal to within rounding
        double[] celsius = [36.4, 36.6, 36.7, 37.0, 37.2, 37.9, 38.4];
        var temperatures = Matrix<double>.Create(7, 2, (i, j) => j == 0 ? celsius[i] : celsius[i] * 1.8 + 32);

        // the year of birth, and the age in 2026
        double[] births = [1989, 1994, 1992, 1980, 1961, 1980];
        var people = Matrix<double>.Create(6, 2, (i, j) => j == 0 ? births[i] : 2026 - births[i]);

        var error = Assert.Throws<CalculationException>(
            () => LinearRegression.Fit(temperatures, [60, 64, 63, 70, 75, 80, 88]));
        Assert.Contains("a linear combination of the others", error.Message);
        Assert.Throws<CalculationException>(() => LinearRegression.Fit(people, [3, 1, 4, 1, 5, 9]));
    }

    [Fact]
    public void Fit_WhenRoundingAlmostHidesADifference_StillNamesTheInput()
    {
        // the inputs differ by 7.5e-15 in one point. That is just enough before the means are taken out, but not after
        var x = Matrix<double>.From([[1, 1], [-1, -1 + 7.5e-15], [-1, -1], [-1, -1], [-1, -1]]);

        var error = Assert.Throws<CalculationException>(() => LinearRegression.Fit(x, [1, 2, 3, 4, 5]));

        Assert.StartsWith("Input 1 ", error.Message);
    }

    [Fact]
    public void Fit_WhenInputsAreNearlyDependent_StillFindsTheSlopes()
    {
        // from 1960 to 2019, year^2 is almost a line in year. y = 1 + 2 * year + 3 * year^2
        var x = Matrix<double>.Create(60, 2, (i, j) => Math.Pow(1960 + i, j + 1));
        var y = Enumerable.Range(0, 60).Select(i => 1 + 2 * x[i, 0] + 3 * x[i, 1]).ToArray();

        var fit = LinearRegression.Fit(x, y);

        Assert.Equal(1, fit.RSquared, 1e-14);
        Assert.Equal(3, fit.Slopes[1], 1e-9);
    }

    [Fact]
    public void Fit_WhenGivenVectorsAndSlices_GivesTheSameLine()
    {
        Vector<double> x = [1, 2, 3, 4], y = [2, 3, 5, 4], errors = [1, 1, 2, 1];
        double[] longer = [1, 2, 3, 4, 100];
        var table = Matrix<double>.FromColumns(longer[..4]);

        var expected = LinearRegression.Fit([1, 2, 3, 4], [2, 3, 5, 4], [1, 1, 2, 1]);

        AssertClose(expected.Slopes, LinearRegression.Fit(x, y, errors).Slopes, 0);
        AssertClose(expected.Slopes, LinearRegression.Fit(longer.AsSpan(..4), y, errors).Slopes, 0);
        AssertClose(expected.Slopes, LinearRegression.Fit(table, y, errors).Slopes, 0);

        // what comes out goes back in: a line through the residuals is flat
        Assert.Equal(0, LinearRegression.Fit(x, LinearRegression.Fit(x, y).Residuals).Slopes[0], 1e-15);
    }

    [Fact]
    public void Fit_WhenNoPointsAreLeftForTheNoise_Throws()
    {
        var error = Assert.Throws<ArgumentException>("x", () => LinearRegression.Fit([1, 2], [3, 5]));

        Assert.Contains("At least 3 points", error.Message);
    }

    [Fact]
    public void Fit_WhenLengthsDiffer_Throws()
    {
        Assert.Throws<ArgumentException>("y", () => LinearRegression.Fit([1, 2, 3], [1, 2]));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Fit_WhenAValueIsNotFinite_NamesItsPosition(double value)
    {
        var inX = Assert.Throws<ArgumentException>("x", () => LinearRegression.Fit([1, 2, value], [1, 2, 3]));
        var inY = Assert.Throws<ArgumentException>("y", () => LinearRegression.Fit([1, 2, 3], [1, value, 3]));

        Assert.Contains("x[2]", inX.Message);
        Assert.Contains("y[1]", inY.Message);

        var x = Matrix<double>.From([[1, 5], [2, value], [4, 3], [8, 1]]);
        var inMatrix = Assert.Throws<ArgumentException>("x", () => LinearRegression.Fit(x, [1, 2, 3, 4]));
        Assert.Contains("(1, 1)", inMatrix.Message);
    }

    [Fact]
    public void Methods_WhenGivenBadArguments_Throw()
    {
        var fit = WorkedExample();

        // it reads as two points, but is one point with two inputs
        var list = Assert.Throws<ArgumentException>("x", () => fit.Predict([1, 2]));
        Assert.StartsWith(
            "This takes one point, and the number of inputs is 1, but the length of x is 2. Give a value for each " +
            "input. For many points, predict each of them", list.Message);
        Assert.Throws<ArgumentException>("x", () => fit.StandardErrorAt(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.StandardErrorOfSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.ConfidenceIntervalForSlope(-1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => fit.ConfidenceIntervalAt(1, 95));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => fit.PredictionIntervalAt(1, 95));
    }

    // ----- points with errors of their own ------

    [Fact]
    public void Fit_WhenPointsHaveErrors_CountsEachBySquareOfItsError()
    {
        // errors of 1, 1 and 2 give weights of 1, 1 and 1/4, which add up to 9/4
        // the means are x = (0 + 1 + 2/4) / (9/4) = 2/3 and y = (1 + 2 + 6/4) / (9/4) = 2
        // slope = sum(w * (x - 2/3) * (y - 2)) / sum(w * (x - 2/3)^2) = (2/3 + 0 + 4/3) / (4/9 + 1/9 + 4/9) = 2
        var fit = LinearRegression.Fit([0, 1, 2], [1, 2, 6], standardErrors: [1, 1, 2]);

        Assert.Equal(2, fit.Slopes[0], 1e-14);
        Assert.Equal(2.0 / 3, fit.Intercept, 1e-14);

        // divided by the errors these are 1/3, -2/3 and 2/3. Their squares add up to 1, with 1 degree of freedom
        AssertClose([1.0 / 3, -2.0 / 3, 4.0 / 3], fit.Residuals, 1e-14);
        Assert.Equal(1, fit.ResidualStandardDeviation, 1e-14);

        // sum(w * (y - 2)^2) = 1 + 0 + 4 = 5
        Assert.Equal(1 - 1.0 / 5, fit.RSquared, 1e-14);

        // sum(w * (x - 2/3)^2) = 1, and at the mean the variance is 1 / sum(w) = 4/9
        Assert.Equal(1, fit.StandardErrorOfSlope(0), 1e-14);
        Assert.Equal(2.0 / 3, fit.StandardErrorAt(2.0 / 3), 1e-14);
    }

    [Fact]
    public void Fit_WhenAPointHasHalfTheError_CountsItFourTimes()
    {
        var fit = LinearRegression.Fit([1, 2, 4, 7], [3, 1, 6, 5], [1, 0.5, 1, 1]);
        var repeated = LinearRegression.Fit([1, 2, 2, 2, 2, 4, 7], [3, 1, 1, 1, 1, 6, 5]);

        Assert.Equal(repeated.Slopes[0], fit.Slopes[0], 1e-14);
        Assert.Equal(repeated.Intercept, fit.Intercept, 1e-14);
    }

    [Fact]
    public void Fit_WhenGivenASwingingPendulum_AgreesWithExactFractions()
    {
        // the length of a pendulum, and the square of the time for one swing. The time is measured to within 0.02, so
        // its square to within 2 * time * 0.02. Expected values from exact fractions. SciPy's
        // curve_fit(..., sigma=errors) agrees with them to 8 digits, where its search stops
        double[] lengths = [0.2, 0.4, 0.6, 0.8, 1];
        double[] times = [0.90, 1.27, 1.55, 1.80, 2.00];
        double[] squares = [.. times.Select(time => time * time)];
        double[] errors = [.. times.Select(time => 2 * time * 0.02)];

        var fit = LinearRegression.Fit(lengths, squares, errors);

        Assert.Equal(4.006802935336723, fit.Slopes[0], 1e-13);
        Assert.Equal(0.00893590804567801, fit.Intercept, 1e-13);
        Assert.Equal(0.022725348367352415, fit.StandardErrorOfSlope(0), 1e-13);
        Assert.Equal(0.011668555069422132, fit.StandardErrorAt(0), 1e-13);

        // from curve_fit(..., absolute_sigma=True), which takes the errors at their word
        Assert.Equal(0.08918575, fit.StandardErrorOfSlope(0) / fit.ResidualStandardDeviation, 1e-6);
    }

    [Fact]
    public void StandardErrors_WhenSeveralInputsHaveErrors_AgreeWithTheTextbookFormula()
    {
        // with W = 1 / error^2 on the diagonal, the coefficients are (A^T * W * A)^-1 * A^T * W * y
        var inputs = Matrix<double>.Create(30, 2, (i, j) => 5 * Math.Sin(i * (j + 1)) + j);
        var y = Enumerable.Range(0, 30).Select(i => Math.Cos(7 * i)).ToArray();
        var errors = Enumerable.Range(0, 30).Select(i => 0.1 + i % 4).ToArray();
        var a = Matrix<double>.Create(30, 3, (i, j) => (j == 0 ? 1 : inputs[i, j - 1]) / errors[i]);
        var inverse = Cholesky<double>.Factorize(a.Transpose() * a).Inverse();
        var expected = inverse * (a.Transpose() * Vector<double>.Create(30, i => y[i] / errors[i]));

        var fit = LinearRegression.Fit(inputs, y, errors);

        AssertClose([expected[1], expected[2]], fit.Slopes, 1e-13);
        Assert.Equal(expected[0], fit.Intercept, 1e-13);

        var point = Vector<double>.From([1, 2, -3]);
        var error = fit.ResidualStandardDeviation * Math.Sqrt(point.Dot(inverse * point));
        Assert.Equal(error, fit.StandardErrorAt([2, -3]), 1e-13);
    }

    [Fact]
    public void Fit_WhenAllErrorsAreEqual_GivesThePlainFit()
    {
        double[] x = [1, 2, 4, 7];
        double[] y = [3, 1, 6, 5];
        var plain = LinearRegression.Fit(x, y);

        var fit = LinearRegression.Fit(x, y, [0.3, 0.3, 0.3, 0.3]);

        Assert.Equal(plain.Slopes[0], fit.Slopes[0], 1e-14);
        Assert.Equal(plain.RSquared, fit.RSquared, 1e-14);
        Assert.Equal(plain.StandardErrorAt(3), fit.StandardErrorAt(3), 1e-14);
        Assert.Equal(plain.ResidualStandardDeviation / 0.3, fit.ResidualStandardDeviation, 1e-13);

        var expected = plain.PredictionIntervalAt(3, 0.9);
        var actual = fit.PredictionIntervalAt(3, 0.9);
        Assert.Equal(expected.Lower, actual.Lower, 1e-13);
        Assert.Equal(expected.Upper, actual.Upper, 1e-13);
    }

    [Fact]
    public void Fit_WhenEveryErrorIsManyTimesLarger_GivesTheSameIntervals()
    {
        // only their ratios count
        double[] errors = [1, 3, 2, 5];
        var expected = LinearRegression.Fit([1, 2, 4, 7], [3, 1, 6, 5], errors);

        var fit = LinearRegression.Fit([1, 2, 4, 7], [3, 1, 6, 5], [.. errors.Select(error => 1e100 * error)]);
        errors[0] = 100;

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], 1e-14);
        Assert.Equal(expected.StandardErrorAt(3), fit.StandardErrorAt(3), 1e-14);
        Assert.Equal(expected.ResidualStandardDeviation, 1e100 * fit.ResidualStandardDeviation, 1e-14);
    }

    [Fact]
    public void Fit_WhenTimestampsHaveErrors_KeepsTheDigits()
    {
        const double Start = 1.7e9;
        double[] errors = [1, 3, 0.1, 2];
        var expected = LinearRegression.Fit([0, 1, 3, 4], [0, 2, 3, 5], errors);

        var fit = LinearRegression.Fit([Start, Start + 1, Start + 3, Start + 4], [0, 2, 3, 5], errors);

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], 1e-14);
        Assert.Equal(expected.Predict(3), fit.Predict(Start + 3), 1e-14);
    }

    [Fact]
    public void Intervals_WhenErrorsDiffer_HoldWithThemAndNotWithout()
    {
        // the true line is 1 + 2x, and the noise grows tenfold along it. Without the errors, the fit takes the noise at
        // the far end to be that of an average point
        const int Samples = 3_000;
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        double[] errors = [.. x.Select(value => 0.1 + 0.1 * value)];
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var (slopeHits, lineHits, plainHits) = (0, 0, 0);
        for (var sample = 0; sample < Samples; sample++)
        {
            double[] y = [.. x.Zip(errors, (value, error) => 1 + 2 * value + error * normal.Sample(random))];
            var fit = LinearRegression.Fit(x, y, errors);

            var slope = fit.ConfidenceIntervalForSlope(0, 0.95);
            if (slope.Lower <= 2 && 2 <= slope.Upper) slopeHits++;

            var line = fit.ConfidenceIntervalAt(9, 0.95);
            if (line.Lower <= 19 && 19 <= line.Upper) lineHits++;

            var plain = LinearRegression.Fit(x, y).ConfidenceIntervalAt(9, 0.95);
            if (plain.Lower <= 19 && 19 <= plain.Upper) plainHits++;
        }

        AssertShare(0.95, slopeHits, Samples);
        AssertShare(0.95, lineHits, Samples);
        Assert.InRange(plainHits, 0, 0.9 * Samples);
    }

    [Fact]
    public void PredictionIntervalAt_WhenErrorsDiffer_Throws()
    {
        var fit = LinearRegression.Fit([0, 1, 2], [1, 2, 6], [1, 1, 2]);

        var error = Assert.Throws<InvalidOperationException>(() => fit.PredictionIntervalAt(1, 0.95));

        Assert.Contains("different standard errors", error.Message);
    }

    [Fact]
    public void PredictionIntervalAt_WhenErrorsDifferOnlyByRounding_GivesThePlainInterval()
    {
        const double SameButForRounding = 0.1 * 3 / 3;
        Assert.NotEqual(0.1, SameButForRounding);

        var interval = LinearRegression.Fit([0, 1, 2], [1, 2, 6], [0.1, SameButForRounding, 0.1])
            .PredictionIntervalAt(1, 0.95);

        var expected = WorkedExample().PredictionIntervalAt(1, 0.95);
        Assert.Equal(expected.Lower, interval.Lower, 1e-12);
        Assert.Equal(expected.Upper, interval.Upper, 1e-12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Fit_WhenAnErrorIsNotAboveZero_NamesIt(double bad)
    {
        var error = Assert.Throws<ArgumentException>(
            "standardErrors", () => LinearRegression.Fit([1, 2, 3], [3, 5, 4], [1, bad, 1]));

        Assert.StartsWith($"standardErrors[1] is {bad}", error.Message);
    }

    [Fact]
    public void Fit_WhenAnErrorIsMissing_Throws()
    {
        var error = Assert.Throws<ArgumentException>(
            "standardErrors", () => LinearRegression.Fit([1, 2, 3], [3, 5, 4], [1, 1]));

        Assert.Contains("Give one for each point", error.Message);
    }

    /// <summary>The points (0, 1), (1, 2) and (2, 6), which are not on one line.</summary>
    private static LinearRegression WorkedExample() => LinearRegression.Fit([0, 1, 2], [1, 2, 6]);
}
