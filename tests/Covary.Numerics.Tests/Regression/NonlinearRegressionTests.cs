using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class NonlinearRegressionTests
{
    [Fact]
    public void Fit_WhenGivenWorkedExample_FindsTheCurveAndTheNoise()
    {
        // the curve p^2 * x is a line through 0, so p^2 = sum(x * y) / sum(x^2) = (3 + 20 + 33) / (1 + 4 + 9) = 4
        var fit = WorkedExample();

        AssertClose([2], fit.Parameters, 1e-10);
        Assert.Equal(8, fit.Predict(2), 1e-10);

        // the curve gives 4, 8 and 12, where y is 3, 10 and 11
        AssertClose([-1, 2, -1], fit.Residuals, 1e-10);

        // the squares of the residuals add up to 6, and 3 points less 1 parameter leaves 2 degrees of freedom
        Assert.Equal(2, fit.DegreesOfFreedom);
        Assert.Equal(Math.Sqrt(3), fit.ResidualStandardDeviation, 1e-10);
    }

    [Fact]
    public void Intervals_WhenGivenWorkedExample_ReachTheExpectedEnds()
    {
        var fit = WorkedExample();

        // the variance of the slope p^2 is 3 / sum(x^2) = 3/14. It changes by 2p = 4 for each 1 of p
        // so p has a standard error of root(3/14) / 4. At x = 2 the curve is 2 * p^2
        Assert.Equal(Math.Sqrt(3.0 / 14) / 4, fit.StandardErrorOfParameter(0), 1e-10);
        Assert.Equal(Math.Sqrt(3.0 / 14) * 2, fit.StandardErrorAt(2), 1e-10);

        // with 2 degrees of freedom, the middle half of StudentT runs from -root(2/3) to root(2/3)
        var parameter = fit.ConfidenceIntervalForParameter(0, 0.5);
        Assert.Equal(2 - Math.Sqrt(1.0 / 7) / 4, parameter.Lower, 1e-10);
        Assert.Equal(2 + Math.Sqrt(1.0 / 7) / 4, parameter.Upper, 1e-10);

        var curve = fit.ConfidenceIntervalAt(2, 0.5);
        Assert.Equal(8 - Math.Sqrt(4.0 / 7), curve.Lower, 1e-10);
        Assert.Equal(8 + Math.Sqrt(4.0 / 7), curve.Upper, 1e-10);

        // a new y brings noise of its own, with variance 3, and 3 * 2/3 = 2
        var next = fit.PredictionIntervalAt(2, 0.5);
        Assert.Equal(8 - Math.Sqrt(2 + 4.0 / 7), next.Lower, 1e-10);
        Assert.Equal(8 + Math.Sqrt(2 + 4.0 / 7), next.Upper, 1e-10);
        Assert.Equal(0.5, next.Probability);
    }

    [Fact]
    public void Fit_WhenTheCurveIsALine_AgreesWithLinearRegression()
    {
        double[] x = [0, 1, 2, 5, 9];
        double[] y = [2, 1, 4, 3, 8];

        var line = LinearRegression.Fit(x, y);
        var fit = NonlinearRegression.Fit(x, y, (x, p) => p[0] + p[1] * x, [0, 0]);

        AssertClose([line.Intercept, line.Slopes[0]], fit.Parameters, 1e-12);
        Assert.Equal(line.StandardErrorAt(0), fit.StandardErrorOfParameter(0), 1e-12);
        Assert.Equal(line.StandardErrorOfSlope(0), fit.StandardErrorOfParameter(1), 1e-12);
        Assert.Equal(line.PredictionIntervalAt(4, 0.95).Upper, fit.PredictionIntervalAt(4, 0.95).Upper, 1e-11);
    }

    // ----- NIST's certified answers ------

    // NIST works these out with 128 bits of precision, about 38 digits, from two starts, the first far away:
    // https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml. All five are in its group of the highest difficulty

    [Theory]
    [InlineData(1, 1)]
    [InlineData(100, 0.75)]
    public void Fit_WhenGivenBoxBod_AgreesWithTheCertifiedValues(double a, double b)
    {
        // the oxygen that bacteria use up in polluted water, after some days
        var fit = NonlinearRegression.Fit(
            [1, 2, 3, 5, 7, 10],
            [109, 149, 149, 191, 213, 224],
            (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)),
            [a, b]);

        AssertCertified(fit, [213.80940889, 0.54723748542], [12.354515176, 0.10455993237], 17.088072423);
    }

    [Theory]
    [InlineData(100, 10, 1, 1)]
    [InlineData(700, 5, 0.75, 1.3)]
    public void Fit_WhenGivenRat43_AgreesWithTheCertifiedValues(double a, double b, double c, double d)
    {
        // how onions grow: slowly, then fast, then slowly again
        var fit = NonlinearRegression.Fit(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            [
                16.08, 33.83, 65.80, 97.20, 191.55, 326.20, 386.87, 520.53,
                590.03, 651.92, 724.93, 699.56, 689.96, 637.56, 717.41
            ],
            (x, p) => p[0] / Dual.Pow(1 + Dual.Exp(p[1] - p[2] * x), 1 / p[3]),
            [a, b, c, d]);

        AssertCertified(
            fit,
            [699.64151270, 5.2771253025, 0.75962938329, 1.2792483859],
            [16.302297817, 2.0828735829, 0.19566123451, 0.68761936385],
            28.262414662);
    }

    [Theory]
    [InlineData(25, 39, 41.5, 39)]
    [InlineData(0.25, 0.39, 0.415, 0.39)]
    public void Fit_WhenGivenMgh09_AgreesWithTheCertifiedValues(double a, double b, double c, double d)
    {
        // four parameters that nearly do the same, so rounding costs the most digits here
        var fit = NonlinearRegression.Fit(
            [4, 2, 1, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625],
            [0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246],
            (x, p) => p[0] * (x * x + x * p[1]) / (x * x + x * p[2] + p[3]),
            [a, b, c, d]);

        AssertCertified(
            fit,
            [0.19280693458, 0.19128232873, 0.12305650693, 0.13606233068],
            [0.011435312227, 0.19633220911, 0.080842031232, 0.090025542308],
            0.0066279236551);
    }

    [Fact]
    public void Fit_WhenGivenMgh10_AgreesWithTheCertifiedValues()
    {
        // the resistance of a thermistor by temperature. From NIST's first start, [2, 400000, 25000], this throws
        var fit = NonlinearRegression.Fit(
            [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125],
            [34780, 28610, 23650, 19630, 16370, 13720, 11540, 9744, 8261, 7030, 6005, 5147, 4427, 3820, 3307, 2872],
            (x, p) => p[0] * Dual.Exp(p[1] / (x + p[2])),
            [0.02, 4000, 250]);

        AssertCertified(
            fit,
            [0.0056096364710, 6181.3463463, 345.22363462],
            [0.00015687892471, 23.309021107, 0.78486103508],
            2.6009740065);
    }

    [Fact]
    public void Fit_WhenGivenThurber_AgreesWithTheCertifiedValues()
    {
        // how easily electrons move through a semiconductor, by the logarithm of their density
        double[][] starts = [[1000, 1000, 400, 40, 0.7, 0.3, 0.03], [1300, 1500, 500, 75, 1, 0.4, 0.05]];
        var fits = starts.Select(start => NonlinearRegression.Fit(
            [
                -3.067, -2.981, -2.921, -2.912, -2.840, -2.797, -2.702, -2.699, -2.633, -2.481, -2.363, -2.322, -1.501,
                -1.460, -1.274, -1.212, -1.100, -1.046, -0.915, -0.714, -0.566, -0.545, -0.400, -0.309, -0.109, -0.103,
                0.010, 0.119, 0.377, 0.790, 0.963, 1.006, 1.115, 1.572, 1.841, 2.047, 2.200
            ],
            [
                80.574, 84.248, 87.264, 87.195, 89.076, 89.608, 89.868, 90.101, 92.405, 95.854, 100.696, 101.060,
                401.672, 390.724, 567.534, 635.316, 733.054, 759.087, 894.206, 990.785, 1090.109, 1080.914, 1122.643,
                1178.351, 1260.531, 1273.514, 1288.339, 1327.543, 1353.863, 1414.509, 1425.208, 1421.384, 1442.962,
                1464.350, 1468.705, 1447.894, 1457.628
            ],
            (x, p) => (p[0] + x * (p[1] + x * (p[2] + x * p[3]))) / (1 + x * (p[4] + x * (p[5] + x * p[6]))),
            start));

        Assert.All(fits, fit => AssertCertified(
            fit,
            [1288.1396800, 1491.0792535, 583.23836877, 75.416644291, 0.96629502864, 0.39797285797, 0.049727297349],
            [4.6647963344, 39.571156086, 28.698696102, 5.5675370270, 0.031333340687, 0.014984928198, 0.0065842344623],
            13.714600784,
            tolerance: 1e-6)); // a start that differs by 1e-9 moves the last step by up to 4e-7
    }

    // ----- what must not matter ------

    [Theory]
    [InlineData(1.0 / 1048576, 1)]
    [InlineData(1048576, 1)]
    [InlineData(1, 1.0 / 1048576)]
    [InlineData(1, 1048576)]
    [InlineData(1.0 / 1073741824, 1048576)] // about nanometres
    public void Fit_WhenTheUnitsChange_TakesTheSameSteps(double unitOfX, double unitOfY)
    {
        // a power of 2 makes no rounding error, so every step has to be the same, and so is the last digit
        var expected = Decay(Hours, Readings, [1, 1, 0]);

        var fit = Decay(
            [.. Hours.Select(x => x * unitOfX)],
            [.. Readings.Select(y => y * unitOfY)],
            [unitOfY, 1 / unitOfX, 0]);

        double[] units = [unitOfY, 1 / unitOfX, unitOfY];
        for (var j = 0; j < 3; j++)
        {
            Assert.Equal(expected.Parameters[j], fit.Parameters[j] / units[j]);
            Assert.Equal(expected.StandardErrorOfParameter(j), fit.StandardErrorOfParameter(j) / units[j]);
        }
    }

    [Theory]
    [InlineData(100, 5, -50)]
    [InlineData(1, 0, 0)] // a flat curve, where the first and the last parameter do the same
    [InlineData(0, 1, 0)] // the second parameter has no effect yet
    public void Fit_WhenTheStartIsPoor_StillFindsTheCurve(double a, double b, double c)
    {
        var expected = Decay(Hours, Readings, [3, 0.7, 1]);

        AssertClose(expected.Parameters, Decay(Hours, Readings, [a, b, c]).Parameters, 1e-7);
    }

    [Fact]
    public void Fit_WhenWholeStepsJumpOverTheAnswer_ShortensThem()
    {
        // a bell curve with much noise. A whole step from one side of the answer lands almost as far on the other side
        double[] y = [-1.831, -0.269, 0.477, 0.160, -0.650, -1.340, -1.767, -0.427, -0.708];

        var fit = NonlinearRegression.Fit(
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            y,
            (x, p) => p[0] * Dual.Exp(-(x - p[1]) * (x - p[1]) / (p[2] * p[2])) + p[3],
            [4, 2.2, 1.4, -2]);

        Assert.Equal(2.32, fit.Parameters[1], 0.01);
    }

    [Fact]
    public void Fit_WhenThereIsNoNoise_FindsTheExactParameters()
    {
        var fit = Decay(Hours, [.. Hours.Select(x => 3 * Math.Exp(-0.7 * x) + 1)], [1, 1, 0]);

        AssertClose([3, 0.7, 1], fit.Parameters, 1e-13);
        Assert.Equal(0, fit.ResidualStandardDeviation, 1e-14);
        Assert.Equal(0, fit.StandardErrorOfParameter(1), 1e-14);
    }

    [Fact]
    public void Intervals_WhenTheCurvePassesThroughEveryPoint_ThrowWherePredictDoesNot()
    {
        var fit = Decay(Hours, [.. Hours.Select(x => 3 * Math.Exp(-0.7 * x) + 1)], [1, 1, 0]);

        Assert.Throws<CalculationException>(() => fit.ConfidenceIntervalForParameter(1, 0.95));
        Assert.Throws<CalculationException>(() => fit.ConfidenceIntervalAt(0, 0.95));
        Assert.Throws<CalculationException>(() => fit.PredictionIntervalAt(0, 0.95));
        Assert.Equal(4, fit.Predict(0), 1e-13);
    }

    [Fact]
    public void Intervals_WhenLargeTermsCancelOnAnExactCurve_StillThrow()
    {
        // y = 300.1 - 0.3 * x. The residuals are the rounding of the terms, and so are larger than the rounding of y
        var fit = NonlinearRegression.Fit(
            [997, 998, 999, 1001, 1002, 1003], [1, 0.7, 0.4, -0.2, -0.5, -0.8], (x, p) => p[0] + p[1] * x, [1, 1]);

        Assert.Throws<CalculationException>(() => fit.PredictionIntervalAt(1000, 0.95));
    }

    [Fact]
    public void Intervals_WhenTheNoiseIsTiny_HaveItsWidth()
    {
        // the worked example with a billionth of its noise, around the same curve
        var fit = NonlinearRegression.Fit([1, 2, 3], [4 - 1e-9, 8 + 2e-9, 12 - 1e-9], (x, p) => p[0] * p[0] * x, [1]);

        var parameter = fit.ConfidenceIntervalForParameter(0, 0.5);
        var curve = fit.ConfidenceIntervalAt(2, 0.5);
        var next = fit.PredictionIntervalAt(2, 0.5);

        Assert.Equal(2e-9 * Math.Sqrt(1.0 / 7) / 4, parameter.Upper - parameter.Lower, 1e-13);
        Assert.Equal(2e-9 * Math.Sqrt(4.0 / 7), curve.Upper - curve.Lower, 1e-13);
        Assert.Equal(2e-9 * Math.Sqrt(2 + 4.0 / 7), next.Upper - next.Lower, 1e-13);
    }

    [Fact]
    public void Fit_WhenTheCurveChangesItsParameters_GivesTheSameAnswer()
    {
        var expected = Decay(Hours, Readings, [1, 1, 0]);

        var fit = NonlinearRegression.Fit(Hours, Readings, (x, p) =>
        {
            var value = p[0] * Dual.Exp(-p[1] * x) + p[2];
            p[0] = 99;
            return value;
        }, [1, 1, 0]);

        AssertClose(expected.Parameters, fit.Parameters, 0);
        Assert.Equal(expected.StandardErrorAt(2), fit.StandardErrorAt(2));
    }

    [Fact]
    public void Results_WhenParametersAndResidualsAreChanged_StayThoseOfTheFit()
    {
        var fit = WorkedExample();

        fit.Parameters[0] = 100;
        fit.Residuals[0] = 100;

        Assert.Equal(8, fit.Predict(2), 1e-10);
        Assert.Equal(Math.Sqrt(3), fit.ResidualStandardDeviation, 1e-10);
        var interval = fit.ConfidenceIntervalForParameter(0, 0.5);
        Assert.Equal(2, (interval.Lower + interval.Upper) / 2, 1e-10);
    }

    [Fact]
    public void Intervals_WhenRepeatedForManySamples_ContainTheTruthAsOftenAsTheySay()
    {
        // the true curve is 3 * exp(-0.7 * x) + 1, with noise that is small next to it
        const int Samples = 400;
        var noise = Normal.FromStandardDeviation(0, 0.05);
        var random = new Random(1);
        var truth = 3 * Math.Exp(-0.7 * 2) + 1;

        var (parameterHits, curveHits, newPointHits) = (0, 0, 0);
        for (var i = 0; i < Samples; i++)
        {
            var y = Hours.Select(x => 3 * Math.Exp(-0.7 * x) + 1 + noise.Sample(random));
            var fit = Decay(Hours, [.. y], [1, 1, 0]);

            var parameter = fit.ConfidenceIntervalForParameter(1, 0.9);
            if (parameter.Lower <= 0.7 && 0.7 <= parameter.Upper) parameterHits++;

            var curve = fit.ConfidenceIntervalAt(2, 0.9);
            if (curve.Lower <= truth && truth <= curve.Upper) curveHits++;

            var newPoint = truth + noise.Sample(random);
            var next = fit.PredictionIntervalAt(2, 0.9);
            if (next.Lower <= newPoint && newPoint <= next.Upper) newPointHits++;
        }

        AssertShare(0.9, parameterHits, Samples);
        AssertShare(0.9, curveHits, Samples);
        AssertShare(0.9, newPointHits, Samples);
    }

    // two parameters each, and the first is a factor in front
    private static readonly (string Name, Func<double, Vector<Dual>, Dual> At)[] PlainCurves =
    [
        ("line", (x, p) => p[0] * (x - p[1])),
        ("decay", (x, p) => p[0] * Dual.Exp(-p[1] * x)),
        ("saturation", (x, p) => p[0] * x / (p[1] + x)),
        ("step", (x, p) => p[0] / (1 + Dual.Exp(p[1] - x))),
        ("wave", (x, p) => p[0] * Dual.Sin(p[1] * x)),
        ("bend", (x, p) => x < p[1] ? p[0] * (p[1] - x) : 0 * p[0]),
        ("V", (x, p) => p[0] * Dual.Abs(x - p[1]))
    ];

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Fit_WhenPointsLieOnAPlainCurve_FindsItsParameters(double unit)
    {
        // the parameters come first, and the points are made from them. The corner of a bend or a V lies on a point for
        // 2 and 3, and between two of them for 2.5
        double[] x = [0, 1, 2, 3, 4, 5, 6];
        var fits =
            from plain in PlainCurves
            from factor in new[] { -3 * unit, 0.5 * unit, 2 * unit }
            from shape in plain.Name is "bend" or "V" ? new[] { 2, 2.5, 3 } : [0.25, 0.5, 1]
            from constant in new[] { 0, unit, 1e4 * unit }
            from start in new[] { 0.9, 1.1 }
            select (plain.Name, plain.At, factor, shape, constant, start);

        foreach (var (name, curve, factor, shape, constant, start) in fits)
        {
            double[] heights = [.. x.Select(x => curve(x, Vector<Dual>.From([factor, shape])).Value)];
            double[] y = [.. heights.Select(height => height + constant)];
            double[] initial = [start * factor, shape / start];

            AssertFinds("curve = y", () => NonlinearRegression.Fit(x, y, (x, p) => curve(x, p) + constant, initial));

            // the errors are smallest where the curve is 0, which for a bend and a V is at the corner
            double[] errors = [.. heights.Select(height => (unit + Math.Abs(height)) / 10)];
            AssertFinds("curve = y with errors", () => NonlinearRegression.Fit(
                x, y, errors, (x, p) => curve(x, p) + constant, initial));

            // Fit cannot see how a constant inside the curve is rounded. From about 100 times the size of the curve, it
            // refuses some of these at the right answer, so the largest constant is left out here
            if (constant > unit) continue;
            AssertFinds("curve - y = 0", () => NonlinearRegression.Fit(
                x, new double[7], (x, p) => curve(x, p) + constant - y[(int)x], initial));

            void AssertFinds(string form, Func<NonlinearRegression> fit)
            {
                Vector<double> found = [];
                var error = Record.Exception(() => found = fit().Parameters);

                Assert.True(
                    error is null
                    && Math.Abs(found[0] - factor) <= 1e-9 * Math.Abs(factor)
                    && Math.Abs(found[1] - shape) <= 1e-9 * shape,
                    $"{form} for the {name} [{factor}, {shape}] + {constant} from [{initial[0]}, {initial[1]}] gave " +
                    (error?.Message ?? $"[{found[0]}, {found[1]}]"));
            }
        }
    }

    // ----- when every y is 0, as for a curve written as "something = 0" ------

    [Fact]
    public void Fit_WhenEveryYIsZero_FindsTheCurve()
    {
        // a * (x - b) + x^2 is closest to 0 where the line a * x - a * b is closest to -x^2. For x = 0 to 5 that is
        // the line 10/3 - 5 * x, so a = -5 and b = 2/3
        var fit = NonlinearRegression.Fit(
            [0, 1, 2, 3, 4, 5], new double[6], (x, p) => p[0] * (x - p[1]) + x * x, [1, 1]);

        AssertClose([-5, 2.0 / 3], fit.Parameters, 1e-12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-9)]
    [InlineData(0.1)]
    public void Fit_WhenPointsAreNearACircle_AgreesWithLinearRegression(double noise)
    {
        // (x - a)^2 + (y - b)^2 = r^2 is also x^2 + y^2 = 2a * x + 2b * y + (r^2 - a^2 - b^2), which is linear in 2a,
        // 2b and the bracket. Both make the same sum of squares small
        var random = new Random(1);
        for (var circle = 0; circle < 50; circle++)
        {
            var (a, b, r) = (10 * random.NextDouble() - 5, 10 * random.NextDouble() - 5, 1 + 4 * random.NextDouble());
            double Near(double value) => value + noise * (random.NextDouble() - 0.5);
            var x = Vector<double>.Create(12, i => Near(a + r * Math.Cos(i)));
            var y = Vector<double>.Create(12, i => Near(b + r * Math.Sin(i)));
            var line = LinearRegression.Fit(
                Matrix<double>.Create(12, 2, (i, j) => j == 0 ? x[i] : y[i]),
                Vector<double>.Create(12, i => x[i] * x[i] + y[i] * y[i]));
            var (centreX, centreY) = (line.Slopes[0] / 2, line.Slopes[1] / 2);
            var radius = Math.Sqrt(line.Intercept + centreX * centreX + centreY * centreY);

            var fit = NonlinearRegression.Fit(
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                new double[12],
                (i, p) => Square(x[(int)i] - p[0]) + Square(y[(int)i] - p[1]) - Square(p[2]),
                [0, 0, 3]);

            // -r is the same circle
            var (p, q, s) = (fit.Parameters[0], fit.Parameters[1], Math.Abs(fit.Parameters[2]));
            AssertClose([centreX, centreY, radius], [p, q, s], 1e-9);
        }

        static Dual Square(Dual value) => value * value;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-6)]
    [InlineData(0.05)]
    [InlineData(0.5)]
    public void Fit_WhenBothSidesMoveByTheSame_GivesTheSameAnswer(double noise)
    {
        // curve = y is the same problem as curve - y = 0, and as curve + 1e6 = y + 1e6
        var random = new Random(2);
        for (var sample = 0; sample < 50; sample++)
        {
            var (a, b, c) = (1 + 4 * random.NextDouble(), 0.4 + random.NextDouble(), 4 * random.NextDouble() - 2);
            double[] y = [.. Hours.Select(x => a * Math.Exp(-b * x) + c + noise * (random.NextDouble() - 0.5))];
            var expected = Decay(Hours, y, [a, b, c]);

            var toZero = NonlinearRegression.Fit(
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                new double[10],
                (i, p) => Curve(Hours[(int)i], p) - y[(int)i],
                [a, b, c]);
            var higher = NonlinearRegression.Fit(
                Hours, [.. y.Select(y => y + 1e6)], (x, p) => Curve(x, p) + 1e6, [a, b, c]);

            // y + 1e6 is rounded to about 1e-10, so fewer digits are left there
            foreach (var (fit, tolerance) in new[] { (toZero, 1e-9), (higher, 1e-6) })
            {
                AssertClose(expected.Parameters, fit.Parameters, tolerance);
                Assert.Equal(expected.StandardErrorOfParameter(1), fit.StandardErrorOfParameter(1), tolerance);
            }
        }

        static Dual Curve(double x, Vector<Dual> p) => p[0] * Dual.Exp(-p[1] * x) + p[2];
    }

    [Fact]
    public void Fit_WhenEveryTermIsZeroAtTheAnswer_FindsIt()
    {
        // 0.1 + 0.2 - 0.3 = 0, so no slope brings p * x + 1 closer to 0. In doubles that sum is 5.6e-17, and p = 0
        // leaves only the residuals to show how large the curve is
        var fit = NonlinearRegression.Fit([0.1, 0.2, -0.3], [0, 0, 0], (x, p) => p[0] * x + 1, [0]);

        Assert.Equal(0, fit.Parameters[0], 1e-15);
        Assert.Equal(Math.Sqrt(3.0 / 2), fit.ResidualStandardDeviation, 1e-15);
    }

    // ----- after the last step ------

    [Fact]
    public void StandardErrors_WhenTheSearchStopsBesideTheAnswer_AreThoseOfTheAnswer()
    {
        // the worked example, from a start so close that |r| does not show the difference. The derivatives of p^2 * x
        // are 2p * x, so those of the start are 3e-10 of themselves too large
        var fit = NonlinearRegression.Fit([1, 2, 3], [3, 10, 11], (x, p) => p[0] * p[0] * x, [2 + 6e-10]);

        Assert.Equal(2, fit.Parameters[0], 1e-14);
        Assert.Equal(Math.Sqrt(3.0 / 14) / 4, fit.StandardErrorOfParameter(0), 1e-15);
        Assert.Equal(Math.Sqrt(3.0 / 14) * 2, fit.StandardErrorAt(2), 1e-14);
    }

    [Fact]
    public void Fit_WhenTheLastStepMakesTwoParametersTheSame_SaysSo()
    {
        // (p0 + p1) * x, with 2 the best sum. Above p1 = 1 + 5e-10, the point at 0 also shows p1 by itself, and asks
        // for 1. The last step goes there, and then no point shows it. |r| does not show a change of 1e-9
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [0, 1, 2, 3],
            [0, 3, 5, 5],
            (x, p) => x == 0 ? (p[1] > 1 + 5e-10 ? p[1] - 1 : 0) : (p[0] + p[1]) * x,
            [1, 1 + 1e-9]));

        Assert.StartsWith("Parameter 1 cannot be told apart from the others", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Fit_WhenTheDerivativeIsNotFiniteAfterTheLastStep_NamesThePoint(double derivative)
    {
        // the slope 2 is closest, and the last step goes there from 2 + 1e-9. Below 2 + 5e-10, the point at 3 still has
        // a value, but its derivative is not a number
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [1, 2, 3],
            [3, 5, 5],
            (x, p) => x == 3 && p[0] < 2 + 5e-10 ? new Dual(p[0].Value * x, derivative) : p[0] * x,
            [2 + 1e-9]));

        Assert.StartsWith($"The derivative of the curve is {derivative} at point 2, for parameter 0", error.Message);
    }

    // ----- when a parameter is 0, or nearly 0 ------

    [Theory]
    [InlineData(11)]
    [InlineData(12)]
    [InlineData(100)]
    public void Fit_WhenTheInterceptIsZero_FindsItFromAnyStart(int points)
    {
        // y = x. Near the answer, only the point at 0 still shows the intercept, and each step leaves a share of it:
        // 0.68 with 11 points, which is 1e-324 after 1,945 steps, and 0.71 with 12, which would need 2,132
        foreach (var (unitOfX, unitOfY) in new[] { (1.0, 1.0), (1e-6, 1e6), (1e6, 1e-6) })
        {
            double[] x = [.. Enumerable.Range(0, points).Select(i => i * unitOfX)];
            double[] y = [.. Enumerable.Range(0, points).Select(i => i * unitOfY)];

            foreach (var (a, b) in new[] { (0.0, 0.0), (1, 1), (-3, 5), (0, 1) })
            {
                var p = NonlinearRegression.Fit(
                    x, y, (t, p) => p[0] + p[1] * t, [a * unitOfY, b * unitOfY / unitOfX]).Parameters;

                AssertClose([0, 1], [p[0] / unitOfY, p[1] * unitOfX / unitOfY], 1e-14); // the rounding of 99
            }
        }
    }

    [Theory]
    [InlineData(1e-12)]
    [InlineData(1e-17)]
    [InlineData(-1e-30)]
    public void Fit_WhenTheInterceptIsTiny_KeepsItsDigits(double intercept)
    {
        // added to 1 or more, 1e-17 is lost, but the point at 0 shows it exactly
        foreach (var points in new[] { 5, 11, 12, 30 })
        {
            double[] x = [.. Enumerable.Range(0, points).Select(i => (double)i)];

            var fit = NonlinearRegression.Fit(
                x, [.. x.Select(t => intercept + t)], (t, p) => p[0] + p[1] * t, [0, 0]);

            var tolerance = intercept == 1e-12 ? 1e-3 : 1e-14; // 1e-12 changes the others too, but is rounded there
            Assert.Equal(1, fit.Parameters[0] / intercept, tolerance);
        }
    }

    [Fact]
    public void Fit_WhenSeveralParametersAreZero_FindsThem()
    {
        double[] x = [.. Enumerable.Range(0, 40).Select(i => (double)i - 5)];
        double[] errors = [.. x.Select(t => 1 + Math.Abs(t))];

        // x^2 + 0 * x + 0, then a decay to 0, and then the same as "something = 0"
        var parabola = NonlinearRegression.Fit(
            x, [.. x.Select(t => t * t)], errors, (t, p) => p[0] + t * (p[1] + t * p[2]), [3, -2, 5]);
        AssertClose([0, 0, 1], parabola.Parameters, 1e-15);

        double[] decay = [.. x.Select(t => 5 * Math.Exp(-0.25 * t))];
        var toZero = NonlinearRegression.Fit(x, decay, (t, p) => p[0] * Dual.Exp(-p[1] * t) + p[2], [4, 0.2, 0.1]);
        AssertClose([5, 0.25, 0], toZero.Parameters, 1e-13);

        var line = NonlinearRegression.Fit(x, new double[40], (t, p) => p[0] + p[1] * t - t, [0, 0]);
        AssertClose([0, 1], line.Parameters, 1e-15);
    }

    [Fact]
    public void Fit_WhenAParabolaIsGivenPointsOnALine_FindsTheLine()
    {
        // y = x is a parabola too, with nothing for the height and the bend. It can also be written as "something = 0"
        double[] x = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5];

        var plain = NonlinearRegression.Fit(x, x, (t, p) => p[0] + t * (p[1] + t * p[2]), [0, 0, 0]);
        AssertClose([0, 1, 0], plain.Parameters, 1e-15);

        var equation = NonlinearRegression.Fit(
            x, new double[10], (t, p) => p[0] + p[1] * t + p[2] * t * t - t, [0, 0, 0]);
        AssertClose([0, 1, 0], equation.Parameters, 1e-15);
    }

    [Fact]
    public void Fit_WhenAParameterIsZeroAndTwoDoTheSame_StillSaysSo()
    {
        // p1 * p2 = 1 fits every point, and so does any other pair with that product
        double[] x = [.. Enumerable.Range(0, 30).Select(i => (double)i)];

        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit(x, x, (t, p) => p[0] + p[1] * p[2] * t, [0.1, 0.9, 1]));

        Assert.Contains("cannot be told apart from the others", error.Message);
    }

    [Fact]
    public void Fit_WhenItEndsFarFromThePoints_DoesNotLookForACurveThroughThem()
    {
        // no S goes through these. Looking for one anyway would end at a steep S whose derivative is NaN, and Fit would
        // complain of a place that nobody asked for
        double[] y = [0, 0, 0, -0.002, -0.001, 0.002, -0.001, 0.758, 0.768, 0.769];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            y,
            (x, p) => p[0] / (1 + Dual.Exp(-p[1] * (x - p[2]))),
            [0.81, 11.61, 6.62]));

        Assert.StartsWith("The fit did not converge", error.Message);
    }

    [Fact]
    public void Fit_WhenTheDerivativeIsInfiniteWhereAParameterIsZero_SaysSo()
    {
        // y = x again, but this curve has no derivative where p0 is exactly 0, which is the answer
        double[] x = [.. Enumerable.Range(0, 12).Select(i => (double)i)];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            x,
            x,
            (t, p) => p[0] + p[1] * t + (p[0].Value == 0 ? Dual.Sqrt(p[1] - p[1].Value) : 0),
            [1, 2]));

        Assert.StartsWith(
            $"The derivative of the curve is {double.PositiveInfinity} at point 0, for parameter 1", error.Message);
    }

    // ----- when x is far from 0 ------

    [Fact]
    public void Fit_WhenALineIsOverSecondsSince1970_FindsItFromAnyStart()
    {
        // from the middle reading, t is -2 to 2, so the slope is sum(t * y) / sum(t^2) = 19.9 / 10, and the height
        // there is the mean, 5.02
        double[] x = [1766620800, 1766620801, 1766620802, 1766620803, 1766620804];
        double[] y = [1, 3.1, 4.9, 7.2, 8.9];
        var intercept = 5.02 - 1.99 * x[2];

        double[][] starts =
            [[0, 0], [1, 1], [intercept, 1.99], [1.001 * intercept, 1.99], [0.99 * intercept, 2], [-intercept, -1.99]];
        foreach (var start in starts)
        {
            var fit = NonlinearRegression.Fit(x, y, (t, p) => p[0] + p[1] * t, start);

            // the terms are 3.5e9, which doubles round to about 5e-7
            Assert.Equal(1.99, fit.Parameters[1], 1e-6);
            for (var i = 0; i < 5; i++) Assert.Equal(5.02 + 1.99 * (i - 2), fit.Predict(x[i]), 5e-6);

            // the squared residuals add up to 0.067, with 3 degrees of freedom
            Assert.Equal(Math.Sqrt(0.067 / 3), fit.ResidualStandardDeviation, 1e-6);
            Assert.Equal(Math.Sqrt(0.067 / 3 / 10), fit.StandardErrorOfParameter(1), 1e-6);
        }
    }

    [Theory]
    [InlineData(1, 2005, 1, 21)] // years
    [InlineData(1, 45658, 1, 9)] // days since 1900
    [InlineData(1, 1766620800, 1, 6)] // seconds since 1970, a second, a minute and an hour apart
    [InlineData(1, 1766620800, 60, 60)]
    [InlineData(1, 1766620800, 3600, 201)]
    [InlineData(1, 1766620800000, 1000, 60)] // milliseconds since 1970
    [InlineData(2, 0, 1, 20)]
    [InlineData(2, 2005, 1, 20)]
    [InlineData(2, 2020, 1.0 / 12, 60)] // months, as years
    [InlineData(2, 45658, 1, 8)]
    [InlineData(2, 1766620800, 3600, 200)]
    public void Fit_WhenXIsFarFromZero_FindsLinesAndParabolasFromAnyStart(
        int degree, double from, double step, int points)
    {
        // no line is closer to 1, -2, 1 than 0, and no parabola to 1, -3, 3, -1. They add up to 0, also times t, and
        // the second also times t^2. So with that as the noise, the closest curve is the one that the points come from
        double[] pattern = degree == 1 ? [1, -2, 1] : [1, -3, 3, -1];
        var range = step * (points - 1);
        double[] x = [.. Enumerable.Range(0, points).Select(i => from + i * step)];

        foreach (var noise in new[] { 0, 1e-9, 0.01, 1 })
        {
            foreach (var last in new[] { 1.0, 2 })
            {
                // a point with twice the error may be 4 times as far away, and counts a quarter as much
                double[] errors = [.. x.Select((_, i) => i / pattern.Length % 2 == 0 ? 1 : last)];
                double[] heights = [.. x.Select(at => Height((at - from) / range))];
                double[] y = [.. heights.Select(
                    (h, i) => h + noise * pattern[i % pattern.Length] * errors[i] * errors[i])];

                // 3 + 2 * t - 4 * t^2 for t = (x - from) / range, written out in x
                var (b, c) = (2 / range, degree == 1 ? 0 : -4 / range / range);
                double[] exact = [3 - b * from + c * from * from, b - 2 * c * from, c];
                double[][] starts =
                [
                    exact, [.. exact.Select(p => 1.001 * p)], [.. exact.Select((p, j) => p * (j == 1 ? 0.99 : 1.01))],
                    [.. exact.Select((p, j) => p * (j == 1 ? 1.5 : 0.5))], [0, 0, 0]
                ];

                var squares = errors.Select((e, i) => Math.Pow(noise * pattern[i % pattern.Length] * e, 2)).Sum();
                var deviation = Math.Sqrt(squares / (points - degree - 1));

                foreach (var start in starts)
                {
                    var fit = NonlinearRegression.Fit(
                        x,
                        y,
                        errors,
                        (x, p) => p[0] + p[1] * x + (degree == 1 ? 0 : p[2] * x * x),
                        start[..(degree + 1)]);

                    // the parabola over hours has terms of 2e7, rounded to 4e-9, and the line over seconds 7e8 to 1e-7
                    for (var i = 0; i < points; i++) Assert.Equal(heights[i], fit.Predict(x[i]), 5e-6);
                    Assert.Equal(deviation, fit.ResidualStandardDeviation, 5e-6);
                }
            }
        }

        double Height(double t) => degree == 1 ? 3 + 2 * t : 3 + 2 * t - 4 * t * t;
    }

    [Fact]
    public void Fit_WhenAWaveIsOverSecondsSince1970_FindsIt()
    {
        // 2 * sin(0.5 * t + 1) + 7 for the seconds t since the first. In x, the phase is about -9e8
        const double From = 1766620800;
        double[] x = [.. Enumerable.Range(0, 20).Select(i => From + i)];
        double[] y = [.. Enumerable.Range(0, 20).Select(t => 2 * Math.Sin(0.5 * t + 1) + 7)];

        foreach (var start in new double[][] { [2, 0.5, 1, 7], [2.1, 0.5, 1.1, 6], [1, 0.48, 1.2, 7.5] })
        {
            var fit = NonlinearRegression.Fit(
                x,
                y,
                (x, p) => p[0] * Dual.Sin(p[1] * x + p[2]) + p[3],
                [start[0], start[1], start[2] - start[1] * From, start[3]]);

            // near 9e8, doubles are 1e-7 apart
            for (var i = 0; i < 20; i++) Assert.Equal(y[i], fit.Predict(x[i]), 5e-6);
        }
    }

    [Theory]
    [InlineData(2020, 1)]
    [InlineData(45658, 1)]
    [InlineData(1766620800, 60)]
    public void Fit_WhenXIsFarFromZeroAndPointsDoNotSettleTheCurve_StillThrows(double from, double step)
    {
        double[] x = [.. Enumerable.Range(0, 10).Select(i => from + i * step)];
        void Refuses(Func<double, double> y, Func<double, Vector<Dual>, Dual> curve, double[] initial) =>
            Assert.Throws<CalculationException>(
                () => NonlinearRegression.Fit(x, [.. x.Select(at => y((at - from) / step))], curve, initial));

        // two constants, a slope that is a product, an S that jumps between two points, and a height of 0
        Refuses(t => 3 + 2 * t, (x, p) => p[0] + p[1] * x + p[2], [1, 1, 1]);
        Refuses(t => 3 + 2 * t, (x, p) => p[0] + p[1] * p[2] * x, [1, 1, 1 / step]);
        Refuses(
            t => 2 / (1 + Math.Exp(-58 * (t - 6.7))),
            (x, p) => p[0] / (1 + Dual.Exp(-p[1] * (x - p[2]))) + p[3],
            [2.1, 63.8 / step, from + 6.6 * step, 0.1]);
        Refuses(_ => 5, (x, p) => p[0] * Dual.Exp(-p[1] * (x - from)) + p[2], [-0.4, 0.5 / step, 5.9]);
    }

    [Fact]
    public void Fit_WhenXIsTooFarFromZero_SaysWhatHelps()
    {
        // over 4 seconds, t^2 and t do the same to within rounding, from any start
        double[] seconds = [1766620800, 1766620801, 1766620802, 1766620803, 1766620804];
        double[] squares = [0, 1, 4, 9, 16];
        Refuses("Parameter 1 cannot be told apart", () => NonlinearRegression.Fit(
            seconds, squares, (t, p) => p[0] + p[1] * t + p[2] * t * t, [0, 0, 1]));

        var parabola = NonlinearRegression.Fit(
            seconds, squares, (t, p) => p[0] + p[1] * (t - 1766620800) + p[2] * Square(t - 1766620800), [0, 0, 1]);
        AssertClose([0, 0, 1], parabola.Parameters, 1e-12);

        // a rate that is 10% off changes exp(-0.2 * 2020) by a factor of e^40, and the height has to make up for it
        double[] years = [2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027, 2028, 2029];
        double[] decay = [.. years.Select(x => 3 * Math.Exp(-0.2 * (x - 2020)))];
        Refuses("The fit did not converge", () => NonlinearRegression.Fit(
            years, decay, (x, p) => p[0] * Dual.Exp(-p[1] * x), [3 * Math.Exp(0.18 * 2020), 0.18]));

        var fromTheFirst = NonlinearRegression.Fit(
            years, decay, (x, p) => p[0] * Dual.Exp(-p[1] * (x - 2020)), [3, 0.18]);
        AssertClose([3, 0.2], fromTheFirst.Parameters, 1e-12);

        static double Square(double value) => value * value;

        static void Refuses(string start, Func<NonlinearRegression> fit)
        {
            var message = Assert.Throws<CalculationException>(fit).Message;
            Assert.StartsWith(start, message);
            Assert.EndsWith("If x is far from 0 beside its range, measure it from its first value instead", message);
        }
    }

    // ----- when the points are far from the curve ------

    [Fact]
    public void Fit_WhenThePointsAreFarFromTheCurve_FindsTheMinimumFromEveryStart()
    {
        // the closest wave, from mpmath with 30 digits. The second derivatives of the curve matter as much as the
        // first ones here, so a whole Gauss-Newton step from beside the answer goes about 35 times too far
        double[] x = [1.0, 6.0, 4.4, 6.2, 0.1, 5.2];
        double[] y = [-2.8, 3.8, -0.5, 0.8, 8.5, 1.8];
        double[] errors = [9.4, 1, 0.1, 0.4, 1, 1];
        double[] expected = [2.210766639, 1.066417942, 1.373581052];

        var random = new Random(1);
        for (var start = 0; start < 50; start++)
        {
            double[] near = [.. expected.Select(p => p * (0.95 + 0.1 * random.NextDouble()))];

            var fit = NonlinearRegression.Fit(x, y, errors, (x, p) => p[0] * Dual.Sin(p[1] * x + p[2]), near);

            AssertClose(expected, fit.Parameters, 1e-5);
        }
    }

    [Theory]
    [InlineData(1e-5, 0.01, true)]
    [InlineData(1e-5, 0.02, false)] // |r| rises by 2e-4 of itself, where 1e-4 is allowed
    [InlineData(1e-4, 0.004, true)]
    [InlineData(1e-4, 0.006, false)] // the curve moves by 6e-7, where root(1000 * 2.2e-16) = 4.7e-7 is allowed
    [InlineData(1e-2, 1e-4, false)] // by 1e-6, and the whole step goes further from the points
    public void Fit_WhenTheLastStepIsTooLong_KeepsTheAnswerIfThatIsLittle(double slope, double step, bool isLittle)
    {
        // the curve gives slope * p and p^2 / 2 for the y 0 and -1, so p = 0 is closest. Next to that, the Gauss-Newton
        // step is -p / slope^2, which is -step. It moves the curve by slope * step, and |r| from 1 to 1 + step^2 / 2
        NonlinearRegression Fit() => NonlinearRegression.Fit(
            [0, 1], [0, -1], (x, p) => x == 0 ? slope * p[0] : p[0] * p[0] / 2, [step * slope * slope]);

        if (!isLittle)
        {
            Assert.Contains("did not converge", Assert.Throws<CalculationException>(Fit).Message);
            return;
        }

        // at p = 0 the residuals are 0 and -1, and only the first point moves with p
        var fit = Fit();
        Assert.Equal(0, fit.Parameters[0], 1e-10);
        AssertClose([0, -1], fit.Residuals, 1e-10);
        Assert.Equal(1, slope * fit.StandardErrorOfParameter(0), 1e-10);
    }

    // ----- when the curve is rounded ------

    [Theory]
    [InlineData(1)]
    [InlineData(1e-3)]
    [InlineData(1e-7)]
    public void Fit_WhenASmallCurveStandsOnALargeConstant_FindsIt(double size)
    {
        // near 1e6, doubles are 1e-10 apart, which is 1e-3 of the smallest curve here
        var random = new Random(3);
        for (var sample = 0; sample < 50; sample++)
        {
            double[] truth = [size * (1 + 2 * random.NextDouble()), 0.3 + random.NextDouble(), 1e6];
            double[] start = [truth[0] * (0.7 + 0.6 * random.NextDouble()), 0.7, 1e6];
            double[] y = [.. Hours.Select(x => truth[0] * Math.Exp(-truth[1] * x) + truth[2])];

            var free = Decay(Hours, y, start);
            var known = NonlinearRegression.Fit(Hours, y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + 1e6, start[..2]);

            foreach (var fit in new[] { free, known })
            {
                Assert.Equal(1, fit.Parameters[0] / truth[0], 1e-9 / size);
                Assert.Equal(truth[1], fit.Parameters[1], 1e-9 / size);
            }
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(0.5, false)]
    public void Fit_WhenASlopeIsNearTheGapBetweenDoubles_NeedsAWholeGap(double gaps, bool isSettled)
    {
        // near 2^20 doubles are 2^-32 apart. With a slope of half of that, every second step of the line is lost, and
        // a slope of 0 is one rounding away, where b does nothing
        var slope = gaps * Math.Pow(2, -32);
        double[] x = [0, 1, 2, 3, 4, 5];
        NonlinearRegression Fit() => NonlinearRegression.Fit(
            x,
            [.. x.Select(x => slope * (x - 2) + 1048576)],
            (x, p) => p[0] * (x - p[1]) + 1048576,
            [slope, 2]);

        if (isSettled)
            AssertClose([slope, 2], Fit().Parameters, 0);
        else
            Assert.StartsWith("Parameter 1 cannot be told apart", Assert.Throws<CalculationException>(Fit).Message);
    }

    [Fact]
    public void Fit_WhenABendLiesOnAPoint_FindsIt()
    {
        // flat up to 4, then up by 2 for each 1 of x. If the bend moves past 4 by one rounding, only the point at 5 is
        // left to show where it is, but that is enough
        var fit = NonlinearRegression.Fit(
            [0, 1, 2, 3, 4, 5], [1, 1, 1, 1, 1, 3], (x, p) => p[0] + p[1] * (x < p[2] ? 0 : x - p[2]), [1, 2, 4]);

        AssertClose([1, 2, 4], fit.Parameters, 1e-12);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void Fit_WhenABendLiesOnThePointWithTheSmallestError_FindsIt(double bend)
    {
        // down to 0 at the bend, and flat from there. The error is 0.1 more than a tenth of y, so the point on the
        // bend counts more than all those before it. One rounding decides whether it moves with the bend
        double[] x = [0, 1, 2, 3, 4, 5, 6];
        double[] y = [.. x.Select(x => 2 * Math.Max(0, bend - x))];

        var fit = NonlinearRegression.Fit(
            x,
            y,
            [.. y.Select(y => 0.1 + y / 10)],
            (x, p) => x < p[1] ? p[0] * (p[1] - x) : 0 * p[0],
            [1, bend + 0.3]);

        AssertClose([2, bend], fit.Parameters, 1e-12);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(3.3)]
    public void Fit_WhenAPointLiesInTheCornerOfAV_FindsIt(double start)
    {
        // the point in the corner has the smallest error. Dual gives |x| a derivative of 0 there, and 1 or -1 beside it
        double[] x = [0, 1, 2, 3, 4, 5, 6];
        double[] y = [.. x.Select(x => 2 * Math.Abs(x - 3))];

        var fit = NonlinearRegression.Fit(
            x, y, [.. y.Select(y => 0.1 + y / 10)], (x, p) => p[0] * Dual.Abs(x - p[1]), [2, start]);

        AssertClose([2, 3], fit.Parameters, 1e-12);
    }

    [Fact]
    public void Fit_WhenALargeResidualHidesTheLastStepToABend_FindsIt()
    {
        // the last point is 1 above the flat part, which no bend can change. So |r| does not show the last 1e-9, and
        // the last step takes the point on the bend, with the smallest error, from one side to the other
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
        double[] y = [6, 4, 2, 0, 0, 0, 0, 1];

        var fit = NonlinearRegression.Fit(
            x,
            y,
            [0.7, 0.5, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1],
            (x, p) => x < p[1] ? p[0] * (p[1] - x) : 0 * p[0],
            [2, 3 + 1e-9]);

        AssertClose([2, 3], fit.Parameters, 1e-12);
    }

    [Fact]
    public void Fit_WhenTheLastStepMovesABendPastAPoint_FindsIt()
    {
        // the first point is 1 away from every curve, which hides 1e-9 in the others. The step from 1 - 5e-10 passes
        // the point at 1, so only one of two points still moves with p
        var fit = NonlinearRegression.Fit(
            [0, 1, 2], [1, 0, 1 - 5e-10], (x, p) => x < p[0] ? 0 : x - p[0], [1 - 5e-10]);

        // the mean of 1 and 1 + 5e-10, which the points at 1 and 2 ask for
        Assert.Equal(2.5e-10, fit.Parameters[0] - 1, 1e-15);
    }

    // ----- points with errors of their own ------

    [Fact]
    public void Fit_WhenPointsHaveErrors_AgreesWithScipy()
    {
        // expected values from scipy.optimize.curve_fit(..., sigma=errors)
        double[] x = [0, 1, 2, 4, 7];
        double[] y = [4.1, 3.2, 2.1, 1.6, 1.3];
        double[] errors = [0.2, 0.1, 0.1, 0.05, 0.02];

        var fit = NonlinearRegression.Fit(
            x, y, errors, (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2], [3, 0.5, 1]);

        AssertClose([3.060224421, 0.532316084577, 1.22589495637], fit.Parameters, 1e-7);
        Assert.Equal(0.296805005076, fit.StandardErrorOfParameter(0), 1e-7);
        Assert.Equal(0.0922719308589, fit.StandardErrorOfParameter(1), 1e-7);
        Assert.Equal(0.0666861774368, fit.StandardErrorOfParameter(2), 1e-7);
        Assert.Equal(y[0] - fit.Predict(0), fit.Residuals[0], 1e-14);
    }

    [Fact]
    public void Fit_WhenALineHasErrors_AgreesWithLinearRegression()
    {
        Vector<double> x = [1, 2, 4, 7];
        Vector<double> y = [3, 1, 6, 5];
        Vector<double> errors = [1, 3, 2, 5];
        var expected = LinearRegression.Fit(x, y, errors);

        var fit = NonlinearRegression.Fit(x, y, errors, (x, p) => p[0] + p[1] * x, [1, 1]);

        Assert.Equal(expected.Slopes[0], fit.Parameters[1], 1e-10);
        Assert.Equal(expected.ResidualStandardDeviation, fit.ResidualStandardDeviation, 1e-10);
        Assert.Equal(expected.StandardErrorAt(3), fit.StandardErrorAt(3), 1e-10);
        AssertClose(expected.Residuals, fit.Residuals, 1e-10);
    }

    [Fact]
    public void Fit_WhenTheLineGoesThroughTheOrigin_AgreesWithScipy()
    {
        // the length of a pendulum, and the square of the time for one swing. Expected values from curve_fit
        double[] lengths = [0.2, 0.4, 0.6, 0.8, 1];
        double[] squares = [0.9 * 0.9, 1.27 * 1.27, 1.55 * 1.55, 1.8 * 1.8, 2 * 2];

        var fit = NonlinearRegression.Fit(lengths, squares, (x, p) => p[0] * x, [1]);

        Assert.Equal(4.01848182, fit.Parameters[0], 1e-8);
        Assert.Equal(0.01128751, fit.StandardErrorOfParameter(0), 1e-8);
    }

    [Fact]
    public void PredictionIntervalAt_WhenAllErrorsAreEqual_IsThatOfThePlainFit()
    {
        double[] x = [1, 2, 4, 7];
        double[] y = [3, 1, 6, 5];

        var expected = NonlinearRegression.Fit(x, y, (x, p) => p[0] * x, [1]).PredictionIntervalAt(3, 0.9);
        var actual = NonlinearRegression.Fit(x, y, [2, 2, 2, 2], (x, p) => p[0] * x, [1]).PredictionIntervalAt(3, 0.9);

        Assert.Equal(expected.Lower, actual.Lower, 1e-10);
        Assert.Equal(expected.Upper, actual.Upper, 1e-10);
    }

    [Fact]
    public void Methods_WhenErrorsDoNotFit_Throw()
    {
        double[] x = [1, 2, 4];
        double[] y = [3, 5, 9];
        NonlinearRegression FitWith(double[] errors) =>
            NonlinearRegression.Fit(x, y, errors, (x, p) => p[0] * x, [1]);

        Assert.Throws<ArgumentException>("standardErrors", () => FitWith([1, 1]));
        Assert.Throws<ArgumentException>("standardErrors", () => FitWith([1, 0, 1]));
        Assert.Throws<InvalidOperationException>(() => FitWith([1, 2, 1]).PredictionIntervalAt(1, 0.95));
    }

    // ----- when there is no answer ------

    [Fact]
    public void Fit_WhenTwoParametersDoTheSame_SaysSo()
    {
        // 2 * 3 and 3 * 2 give the same line
        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit([1, 2, 3, 4], [6, 13, 17, 24], (x, p) => p[0] * p[1] * x, [1, 1]));

        Assert.Contains("cannot be told apart", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(5)]
    public void Fit_WhenYDoesNotVary_SaysThatTheRateCouldBeAnything(double y)
    {
        // a flat curve has a = 0 in a * exp(-b * x) + c, and then b does nothing. After rounding, a is only almost 0
        var error = Assert.Throws<CalculationException>(() => Decay(Hours, [.. Hours.Select(_ => y)], [1, 1, 0]));

        Assert.StartsWith("Parameter 1 cannot be told apart", error.Message);
    }

    [Theory]
    [InlineData(100)]
    [InlineData(1e4)]
    [InlineData(-1e6)]
    public void Fit_WhenYIsLargeAndDoesNotVary_Throws(double y)
    {
        // a = 0 again. The sum is rounded to y while a is still about 1e-16 of y, and then the residuals are exactly 0
        var random = new Random(4);
        for (var sample = 0; sample < 50; sample++)
        {
            double[] start = [4 * random.NextDouble() - 2, 0.1 + 2 * random.NextDouble(), y + random.NextDouble()];
            double[] flat = [.. Hours.Select(_ => y)];
            static Dual Curve(double x, Vector<Dual> p) => p[0] * Dual.Exp(-p[1] * x);

            Refuses(() => Decay(Hours, flat, start));
            Refuses(() => NonlinearRegression.Fit(Hours, new double[10], (x, p) => Curve(x, p) + p[2] - y, start));
            Refuses(() => NonlinearRegression.Fit(Hours, flat, (x, p) => Curve(x, p) + y, start[..2]));
        }

        static void Refuses(Func<NonlinearRegression> fit) =>
            Assert.Contains("cannot be told apart", Assert.Throws<CalculationException>(fit).Message);
    }

    [Fact]
    public void Fit_WhenYDoesNotVary_RefusesEveryPlainCurve()
    {
        // flat points are closest to a factor of 0, and then the other parameter does nothing. So a number for it would
        // be made up. A bend is refused too, but takes 2,000 steps for it
        double[] x = [0, 1, 2, 3, 4, 5, 6];
        var fits =
            from plain in PlainCurves
            where plain.Name != "bend"
            from height in new[] { 0, 1e-6, 1, 1e6 }
            from factor in new[] { -1, 2 }
            from shape in new[] { 0.5, 2 }
            select (plain.Name, plain.At, height, factor, shape);

        foreach (var (name, curve, height, factor, shape) in fits)
        {
            double[] y = [.. x.Select(_ => height)];

            AssertRefuses("known", () => NonlinearRegression.Fit(
                x, y, (x, p) => curve(x, p) + height, [factor, shape]));

            AssertRefuses("unknown", () => NonlinearRegression.Fit(
                x, y, (x, p) => curve(x, p) + p[2], [factor, shape, height + 1]));

            void AssertRefuses(string kind, Func<NonlinearRegression> fit)
            {
                Vector<double>? found = null;
                var error = Record.Exception(() => found = fit().Parameters);

                Assert.True(
                    error is CalculationException,
                    $"The {name} from [{factor}, {shape}], with a height of {height} that is {kind}, gave " +
                    (error?.ToString() ?? string.Join(", ", found!.AsSpan().ToArray())));
            }
        }
    }

    [Fact]
    public void Fit_WhenAParameterIsNotUsed_NamesIt()
    {
        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit([1, 2, 3, 4], [6, 13, 17, 24], (x, p) => p[1] * x, [1, 1]));

        Assert.StartsWith("Parameter 0 ", error.Message);
    }

    [Fact]
    public void Fit_WhenTheCurveIsNotFiniteAtTheStart_NamesThePoint()
    {
        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit([0, 1, 2], [1, 2, 3], (x, p) => p[0] / x, [1]));

        Assert.StartsWith("The curve is ", error.Message);
        Assert.Contains("at point 0", error.Message);
    }

    [Fact]
    public void Fit_WhenTheDerivativeIsNotFinite_NamesTheParameter()
    {
        // root(p) is infinitely steep at 0
        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit([0, 1, 2], [1, 2, 3], (x, p) => p[0] * x + Dual.Sqrt(p[1]), [1, 0]));

        Assert.Contains("for parameter 1", error.Message);
    }

    [Fact]
    public void Fit_WhenADerivativeNearlyOverflows_Throws()
    {
        // 2 * (x + b)^0.05 is not a number below b = 0, so b gets closer and closer to 0. The derivative at x = 0 grows
        // to 1e300 and more. Fit used to complain of a matrix that nobody passed
        double[] y = [-0.006505187398302253, 2.1941543261637158, 2.2193360274706637, 2.2461488390212008,
            2.257760460680317, 2.263909887188022, 2.2576563067483466, 2.2628190606388805];

        Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [0, 1, 2, 3, 4, 5, 6, 7],
            y,
            (x, p) => p[0] * Dual.Pow(x + p[1], p[2]),
            [2.299181066957662, 0.3214236998028298, 0.011613505262687408]));
    }

    [Fact]
    public void Fit_WhenRoundingHidesAnyChangeOfAParameter_NamesIt()
    {
        // beside 1e150, a^2 * x^2 shows nothing for an a of 0.3 and an x of 1e-98
        double[] x = [0, 1e-98, 2e-98, 3e-98, 4e-98];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            x, [1e150, 1e150, 1e150, 1e150, 1e150], (x, p) => p[0] * p[0] * x * x + p[1], [0.3, 1e150]));

        Assert.StartsWith("Parameter 0 cannot be told apart from the others", error.Message);
    }

    [Fact]
    public void Fit_WhenTheClosestCurveIsInfinitelyFarAway_Throws()
    {
        // a * (1 - exp(-b * x)) comes closer and closer to the line 2 * x as a grows and b = 2 / a shrinks
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [1, 2, 3, 4], [2, 4, 6, 8], (x, p) => p[0] * (1 - Dual.Exp(-p[1] * x)), [1, 1]));

        Assert.Contains("did not converge", error.Message);
    }

    [Fact]
    public void Fit_WhenAPoleHasToPassAPoint_FindsTheClosestCurve()
    {
        // a / (x - b) comes closer as b goes up to 2, where the curve has no value at x = 2, and closer still beyond it
        // for one b, the best a is sum(g * y) / sum(g^2) with g = 1 / (x - b). Of all b in steps of 1e-7, 2.0105377 is
        // the best, with a = -0.0421507
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        double[] y = [.. x.Select(x => x == 2 ? 4 : 0.1 * Math.Sin(x))];

        AssertClose(
            [-0.0421507, 2.0105377],
            NonlinearRegression.Fit(x, y, (x, p) => p[0] / (x - p[1]), [1, 1.9]).Parameters,
            1e-7);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e4)]
    [InlineData(1e6)]
    public void Fit_WhenTheBestRateIsInfinite_Throws(double constant)
    {
        // a jump and a drop between two points: the steeper the curve, the closer. On a large constant, rounding hides
        // that the next step would be closer still
        double[] x = [0, 1, 2, 3, 4, 5];
        Refuses(x => x < 2.5 ? 0 : 3, (x, p) => p[0] / (1 + Dual.Exp(-p[1] * (x - p[2]))), [3, 2, 2.4]);
        Refuses(x => x == 0 ? 2 : 0, (x, p) => p[0] * Dual.Exp(-p[1] * x), [1, 1]);

        void Refuses(Func<double, double> y, Func<double, Vector<Dual>, Dual> curve, double[] initial)
        {
            var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
                x, [.. x.Select(x => y(x) + constant)], (x, p) => curve(x, p) + constant, initial));

            Assert.Contains("did not converge", error.Message);
        }
    }

    [Theory]
    [InlineData(30)]
    [InlineData(-30)]
    [InlineData(40)]
    [InlineData(-40)]
    public void Fit_WhenTheRateStartsWhereItDoesNothing_Throws(double rate)
    {
        // 2 * exp(-30) is 2e-13, which is lost beside 10000, so any rate above 30 fits exactly. With a rate of -30 and
        // exp(b * x) it is the same curve
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [0, 1, 2, 3, 4],
            [10002, 10000, 10000, 10000, 10000],
            (x, p) => p[0] * Dual.Exp(-Math.Sign(rate) * p[1] * x) + 10000,
            [2, rate]));

        Assert.StartsWith("Parameter 1 cannot be told apart", error.Message);
    }

    [Theory]
    [InlineData(-10, 1)]
    [InlineData(10, 1)]
    [InlineData(30, 2)]
    public void Fit_WhenTheStartIsFarFromThePeak_ThrowsAndGivesNoAnswer(double center, double width)
    {
        // the bell 2 * exp(-(x - 3)^2 / 0.5), rounded to 2 decimals. From a start far away, the search ends where the
        // curve is almost a flat line. Taken as an answer, that would have parameters from 1e5 to 1e32
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        double[] y = [0, 0, 0.27, 2, 0.27, 0, 0, 0, 0];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            x, y, (x, p) => p[0] * Dual.Exp(-(x - p[1]) * (x - p[1]) / (2 * p[2] * p[2])), [1, center, width]));

        Assert.Contains("did not converge", error.Message);
    }

    [Fact]
    public void Fit_WhenOnlyRoundingSettlesTheParameters_Throws()
    {
        // a bell so narrow that only the point at 2 is on it, so many heights and places fit almost exactly
        double[] x = [0, 1, 2, 3, 4, 5];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            x,
            [.. x.Select(x => 3 * Math.Exp(-(x - 2.4) * (x - 2.4) / 0.04) + 1)],
            (x, p) => p[0] * Dual.Exp(-(x - p[1]) * (x - p[1]) / (p[2] * p[2])) + p[3],
            [3.5, 2.5, 0.3, 0]));

        Assert.Contains("did not converge", error.Message);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Fit_WhenThePointsDoNotSettleTheCurve_Throws(bool yIsInTheCurve)
    {
        // curve - y = 0 has to be refused where curve = y is
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        Refuses(x => 4 * x, (x, p) => p[0] * p[1] * x, [1, 1]);
        Refuses(x => 4 * x, (x, p) => p[0] * x + 0 * p[1], [1, 1]);
        Refuses(_ => 4, (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2], [1, 1, 0]);
        Refuses( // one rate would do
            x => 4 * Math.Exp(-x / 2),
            (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2] * Dual.Exp(-p[3] * x),
            [1, 1, 1, 0.2]);
        Refuses(x => 4 * Math.Exp(-2 * (x - 3) * (x - 3)), Peak, [1, 24, 2, 0]); // a start far from the peak
        Refuses(x => 4 * Math.Exp(-25 * (x - 2.4) * (x - 2.4)), Peak, [4, 2.5, 0.3, 0]); // one point on the peak

        static Dual Peak(double x, Vector<Dual> p) =>
            p[0] * Dual.Exp(-(x - p[1]) * (x - p[1]) / (p[2] * p[2])) + p[3];

        void Refuses(Func<double, double> y, Func<double, Vector<Dual>, Dual> curve, double[] initial) =>
            Assert.Throws<CalculationException>(() => yIsInTheCurve
                ? NonlinearRegression.Fit(x, new double[9], (x, p) => curve(x, p) - y(x), initial)
                : NonlinearRegression.Fit(x, [.. x.Select(y)], curve, initial));
    }

    // 2 / (1 + exp(-rate * (x - middle))) + 100 is an S from 100 to 102
    private static NonlinearRegression FitS(double rate, double middle, double[] start, double unit = 1)
    {
        double[] x = [.. Enumerable.Range(0, 10).Select(i => i * unit)];
        double[] y = [.. x.Select(t => 2 / (1 + Math.Exp(-rate / unit * (t - middle * unit))) + 100)];

        return NonlinearRegression.Fit(
            x, y, (t, p) => S(t, p[0], p[1], p[2]) + 100, [start[0], start[1] / unit, start[2] * unit]);
    }

    private static Dual S(double x, Dual height, Dual rate, Dual middle) =>
        height / (1 + Dual.Exp(-rate * (x - middle)));

    [Theory]
    [InlineData(1)]
    [InlineData(1e-6)]
    [InlineData(1e6)]
    public void Fit_WhenAnSJumpsBetweenTwoPoints_ShowsAnotherOneThatFits(double unit)
    {
        // the jump is between 6 and 7. At 6 the S is 2 * exp(-58 * 0.7) = 5e-18 above 100, which is lost in the sum. At
        // 7 it is 2 * exp(-58 * 0.3) = 6e-8 below 102, so only rate * (7 - middle) is settled
        // rate 52.7 with a middle of 6.67 fits every point exactly. It used to be the answer, with standard errors of 0
        var error = Assert.Throws<CalculationException>(() => FitS(58, 6.7, [2.1, 63.8, 6.6], unit));

        Assert.StartsWith("The points do not settle parameter 1: [", error.Message);
        Assert.EndsWith("or hold a parameter at a value that you know", error.Message);
    }

    [Fact]
    public void Fit_WhenOnlyOnePointShowsTheJump_IsNotSettledByTheTrueCurve()
    {
        // at 6 this S is exp(-55 * 0.6) = 5e-15 above 100, which is lost, and at 7 it is exp(-22) = 3e-10 below 101. So
        // every S with rate * (7 - middle) = 22 fits, such as a rate of 60.5 with a middle of 7 - 22 / 60.5 = 6.636
        double[] truth = [1, 55, 6.6];
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        double[] y = [.. x.Select(t => 1 / (1 + Math.Exp(-55 * (t - 6.6))) + 100)];

        var error = Assert.Throws<CalculationException>(
            () => NonlinearRegression.Fit(x, y, (t, p) => S(t, p[0], p[1], p[2]) + 100, truth));

        Assert.StartsWith("The points do not settle parameter 1", error.Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Fit_WhenRoundingIsTheNoise_RefusesOnlyIfTheStandardErrorsHideIt(double unit)
    {
        // each y is 1 and a few gaps between doubles, so the noise is about one gap. An S with a rate of 4.9 and a
        // middle of 2.30 is as close to these as one with 10.6 and 2.14, but its standard error is only 5% of the rate
        var error = Assert.Throws<CalculationException>(() => FitGaps([0, 1, 10, 54, 55, 55, 55, 55, 55, 55]));
        Assert.StartsWith("The points do not settle parameter 1", error.Message);

        // here others fit as well too, but a standard error of over a tenth of the height says so
        var fit = FitGaps([0, 2, 4, 5, 7, 7]);
        Assert.InRange(fit.StandardErrorOfParameter(0) / fit.Parameters[0], 0.1, 0.2);

        NonlinearRegression FitGaps(double[] gaps)
        {
            var gap = Math.Pow(2, -52);

            return NonlinearRegression.Fit(
                [.. gaps.Select((_, i) => i * unit)],
                [.. gaps.Select(count => 1 + count * gap)],
                (t, p) => S(t, p[0], p[1], p[2]) + 1,
                [gaps[^1] * gap, 4 / unit, 2 * unit]);
        }
    }

    [Theory]
    [InlineData(10)]
    [InlineData(20)]
    [InlineData(30)]
    [InlineData(40)]
    public void Fit_WhenPointsOnBothSidesShowTheJump_FindsHowSteepItIs(double rate)
    {
        // with the middle at 6.5, the S is 2 * exp(-rate / 2) from its ends at both 6 and 7. That is 4e-9 for 40, and
        // the numbers near 100 are 1.4e-14 apart
        foreach (var unit in new[] { 1e-6, 1, 1e6 })
        {
            foreach (var start in new[] { 0.9, 1.1 })
            {
                var p = FitS(rate, 6.5, [2.1, rate * start, 6.4], unit).Parameters;
                AssertClose([2, rate, 6.5], [p[0], p[1] * unit, p[2] / unit], 1e-4);
            }
        }
    }

    [Fact]
    public void Fit_WhenTwoJumpsAreUnsettled_Throws()
    {
        // one S jumps between 2 and 3, and one between 6 and 7. Each leaves its own rate and middle open
        double[] start = [58, 2.7, 58, 6.7];
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        Func<double, Vector<Dual>, Dual> curve = (t, p) => S(t, 2, p[0], p[1]) + S(t, 2, p[2], p[3]) + 100;
        double[] y = [.. x.Select(t => curve(t, Vector<Dual>.Create(4, j => start[j])).Value)];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(x, y, curve, start));

        Assert.StartsWith("The points do not settle parameter 0", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(0)] // throws
    [InlineData(1)] // has the value, but no derivative
    public void Fit_WhenTheCurveHasNoOtherParameters_KeepsTheAnswer(double outside)
    {
        // the start is the answer. Another rate would fit as well, but this curve only has values for rates near 58
        double[] start = [2, 58, 6.7];
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        Dual Curve(double t, Vector<Dual> p) => Math.Abs(p[1].Value - 58) < 5 ? S(t, p[0], p[1], p[2]) + 100
            : outside == 0 ? throw new ArgumentException("no such rate")
            : outside == 1 ? S(t, p[0], p[1], p[2]) + 100 + Dual.Sqrt(p[1] - p[1].Value)
            : outside;
        double[] y = [.. x.Select(t => Curve(t, Vector<Dual>.Create(3, j => start[j])).Value)];

        Assert.Equal(start, NonlinearRegression.Fit(x, y, Curve, start).Parameters.ToArray());
    }

    [Fact]
    public void Fit_WhenCancelledWhileItLooksForOthers_Stops()
    {
        double[] start = [2, 58, 6.7];
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        Dual Curve(double t, Vector<Dual> p) => Math.Abs(p[1].Value - 58) < 5
            ? S(t, p[0], p[1], p[2]) + 100
            : throw new OperationCanceledException();
        double[] y = [.. x.Select(t => Curve(t, Vector<Dual>.Create(3, j => start[j])).Value)];

        Assert.Throws<OperationCanceledException>(() => NonlinearRegression.Fit(x, y, Curve, start));
    }

    [Fact]
    public void Fit_WhenANearlyStraightCurveNeedsOneTermLess_StillFindsIt()
    {
        // 1 + x + 0 * x^2 + ..., up to x^5. The zeros come out as 1e-16 or so, and others like them fit as well, but a
        // sum of powers is always settled
        double[] x = [.. Enumerable.Range(0, 12).Select(i => i / 11.0)];

        var fit = NonlinearRegression.Fit(
            x,
            [.. x.Select(t => 1 + t)],
            (t, p) => p[0] + t * (p[1] + t * (p[2] + t * (p[3] + t * (p[4] + t * p[5])))),
            [2, 2, 1, 1, 1, 1]);

        AssertClose([1, 1, 0, 0, 0, 0], fit.Parameters, 1e-9);
    }

    [Fact]
    public void Fit_WhenOnlyItsMirrorImageFitsToo_KeepsTheAnswer()
    {
        // -a * sin(b * x + c + pi) is the same wave, only a few gaps between doubles high
        double[] x = [0, 1, 2, 3, 4, 5, 6];
        double[] wave = [7.9e-16, 0.987, 0.738];
        double[] y = [.. x.Select(t => wave[0] * Math.Sin(wave[1] * t + wave[2]) - 1)];

        var fit = NonlinearRegression.Fit(x, y, (t, p) => p[0] * Dual.Sin(p[1] * t + p[2]) - 1, wave);

        AssertClose(wave, fit.Parameters, 0.05);
    }

    [Fact]
    public void Fit_WhenOnlyASmallerParameterFitsToo_Throws()
    {
        // a wave of 4 gaps between doubles. No larger height fits, but a smaller one does
        double[] x = [0, 1, 2, 3, 4, 5];
        double[] wave = [5.8e-8, 0.672, 1.65, -1e8];
        double[] y = [.. x.Select(t => wave[0] * Math.Sin(wave[1] * t + wave[2]) + wave[3])];

        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            x, y, (t, p) => p[0] * Dual.Sin(p[1] * t + p[2]) + p[3], wave));

        Assert.StartsWith("The points do not settle parameter", error.Message);
    }

    [Fact]
    public void Fit_WhenTheStandardErrorsAreLarge_GivesThem()
    {
        // both are only a few hundred gaps between doubles high, so rounding is the noise here. Clearly different
        // parameters fit as well, but the standard errors say so
        double[] x = [0, 0, 1, 1, 2, 2, 3, 3];
        double[] decays = [3.916535365332747E-14, 0.13498307947767113, 6.147434176036596E-14, 1.3329690756895436];
        double[] y = [.. x.Select(t => Decays(t, Vector<Dual>.Create(4, j => decays[j])).Value)];
        var fit = NonlinearRegression.Fit(
            x, y, Decays, [3.292469818325643E-14, 0.12720274564574716, 7.193867019988404E-14, 1.3767361824841404]);
        Assert.InRange(fit.StandardErrorOfParameter(0) / fit.Parameters[0], 0.03, 0.1);

        double[] x2 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        double[] hyperbola = [2.623486556276038E-13, 1.860480690403134, 2.3818467540581927, -100];
        double[] y2 = [.. x2.Select(t => Hyperbola(t, Vector<Dual>.Create(4, j => hyperbola[j])).Value)];
        var fit2 = NonlinearRegression.Fit(
            x2, y2, Hyperbola, [3.1295205283433504E-13, 1.4438787808059181, 2.7803217281488783, -99.99999999999999]);
        Assert.InRange(fit2.StandardErrorOfParameter(1) / fit2.Parameters[1], 0.1, 0.5);

        static Dual Decays(double t, Vector<Dual> p) => p[0] * Dual.Exp(-p[1] * t) + p[2] * Dual.Exp(-p[3] * t) - 1;

        static Dual Hyperbola(double t, Vector<Dual> p) =>
            p[0] * Dual.Sqrt(1 + p[1] * (t - p[2]) * (p[1] * (t - p[2]))) + p[3];
    }

    [Fact]
    public void Fit_WhenTheClosestCurveHasNoValue_Throws()
    {
        // the points lie on 2 * x, but the curve only has a value for p below 1, so the search is stuck there
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [1, 2, 3], [2, 4, 6], (x, p) => p[0] < 1 ? p[0] * x : double.NaN, [0.5]));

        Assert.Contains("did not converge", error.Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public void Fit_WhenTheCurveHasNoValueBeyondTheAnswer_FindsIt(int side)
    {
        // the points lie on 1 * x, and the curve only has a value for p up to 1, or only from 1 on. The derivatives on
        // that side settle p
        var fit = NonlinearRegression.Fit(
            [1, 2, 3], [1, 2, 3], (x, p) => side * p[0] <= side ? p[0] * x : double.NaN, [1]);

        Assert.Equal(1, fit.Parameters[0]);
    }

    [Fact]
    public void Fit_WhenTheCurveHasNoValueAfterTheLastStep_Throws()
    {
        // as in Fit_WhenTheLastStepIsTooLong, but the step from 1e-12 to -0.01 ends where the curve has no value
        var error = Assert.Throws<CalculationException>(() => NonlinearRegression.Fit(
            [0, 1], [0, -1], (x, p) => x == 0 ? p[0] / 1e5 : p[0] < 0 ? double.NaN : p[0] * p[0] / 2, [1e-12]));

        Assert.Contains("did not converge", error.Message);
    }

    [Fact]
    public void Fit_WhenNoPointsAreLeftForTheNoise_Throws()
    {
        var error = Assert.Throws<ArgumentException>("x", () => Decay([1, 2, 3], [3, 2, 1], [1, 1, 0]));

        Assert.Contains("At least 4 points", error.Message);
    }

    [Fact]
    public void Fit_WhenGivenBadArguments_Throws()
    {
        Assert.Throws<ArgumentException>("y", () => Decay(Hours, [1, 2], [1, 1, 0]));
        Assert.Throws<ArgumentException>("initial", () => Decay(Hours, Readings, []));
        Assert.Throws<ArgumentException>("initial", () => Decay(Hours, Readings, [1, double.NaN, 0]));
        Assert.Throws<ArgumentException>("x", () => Decay([0, 1, 2, double.NaN], [1, 2, 3, 4], [1, 1, 0]));
        Assert.Throws<ArgumentException>("y", () => Decay([0, 1, 2, 3], [1, 2, 3, double.NaN], [1, 1, 0]));
        Assert.Throws<ArgumentNullException>("curve", () => NonlinearRegression.Fit(Hours, Readings, null!, [1]));
    }

    [Fact]
    public void Methods_WhenGivenBadArguments_Throw()
    {
        var fit = WorkedExample();

        Assert.Throws<ArgumentOutOfRangeException>("x", () => fit.Predict(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("parameter", () => fit.StandardErrorOfParameter(1));
        Assert.Throws<ArgumentOutOfRangeException>("parameter", () => fit.ConfidenceIntervalForParameter(-1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => fit.ConfidenceIntervalAt(1, 95));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => fit.PredictionIntervalAt(1, 95));
    }

    [Fact]
    public void Predict_WhenTheCurveHasNoValueThere_Throws()
    {
        var fit = NonlinearRegression.Fit([1, 2, 4], [2, 1, 1], (x, p) => p[0] / x, [1]);

        Assert.Throws<CalculationException>(() => fit.Predict(0));
    }

    private static readonly double[] Hours = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8];

    // near 3 * exp(-0.7 * x) + 1
    private static readonly double[] Readings = [4.05, 3.08, 2.51, 2.02, 1.77, 1.33, 1.22, 1.06, 1.09, 0.98];

    [Fact]
    public void Fit_WhenTheGuessIsAVector_StartsFromIt()
    {
        var guess = Vector<double>.From([1, 0.5, 0]);

        var fit = NonlinearRegression.Fit(Hours, Readings, (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2], guess);

        Assert.Equal(Decay(Hours, Readings, [1, 0.5, 0]).Parameters.ToArray(), fit.Parameters.ToArray());
    }

    private static NonlinearRegression Decay(double[] x, double[] y, double[] initial) =>
        NonlinearRegression.Fit(x, y, (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2], initial);

    /// <summary>The points (1, 3), (2, 10) and (3, 11), with the curve p^2 * x.</summary>
    private static NonlinearRegression WorkedExample() =>
        NonlinearRegression.Fit([1, 2, 3], [3, 10, 11], (x, p) => p[0] * p[0] * x, [1]);

    /// <summary>Checks 6 digits or more of every parameter, its standard error and the noise.</summary>
    private static void AssertCertified(
        NonlinearRegression fit,
        double[] parameters,
        double[] standardErrors,
        double residualStandardDeviation,
        double tolerance = 2e-7)
    {
        for (var j = 0; j < parameters.Length; j++)
        {
            Assert.Equal(1, fit.Parameters[j] / parameters[j], tolerance);
            Assert.Equal(1, fit.StandardErrorOfParameter(j) / standardErrors[j], tolerance);
        }

        Assert.Equal(1, fit.ResidualStandardDeviation / residualStandardDeviation, 1e-9);
    }
}
