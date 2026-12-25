using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// Noise that may be only rounding, inputs that are almost dependent, and yes and no that hardly overlap, right below
/// and right above each limit. The answers are chosen first, or follow from the points by hand.
/// </summary>
public class RegressionLimitTests
{
    // powers of 2, near 1e-6, 1, 1e6 and 1e10, so that a whole number of gaps between doubles is exact
    private static readonly double[] Sizes = [Math.Pow(2, -20), 1, Math.Pow(2, 20), Math.Pow(2, 33)];

    private static double Gap(double size) => Math.BitIncrement(size) - size;

    // the closest line falls by 0.2 bends from point to point. The squared residuals add up to 2 - 5 * 0.2^2 = 1.8
    // bends^2, with 2 degrees of freedom, so their deviation is root(0.9) = 0.95 bends
    // t is -0.2 / (root(0.9) / root(5)) = -root(2) / 3, and 1 - |t| / root(2 + t^2) = 1 - root(0.1) is its p-value
    private static readonly double[] Steps = [0, 1, 2, 3];
    private static double[] Bent(double size, double bend) => [size, size + bend, size - bend, size];

    [Fact]
    public void TestSlopes_WhenTheNoiseIsAFewGaps_ThrowsOnlyBelowTheLimit()
    {
        // 1e-15 of the size is 4.5 gaps, and the noise is 0.95 times the bend, so 4 gaps are refused and 5 are not
        foreach (var size in Sizes)
        {
            foreach (var bend in new[] { 0, 1, 4 })
            {
                var line = LinearRegression.Fit(Steps, Bent(size, bend * Gap(size)));

                Assert.Throws<CalculationException>(() => line.TestSlopes(..));
                Assert.Throws<CalculationException>(() => line.TestSlope(0));
                Assert.Throws<CalculationException>(() => line.ConfidenceIntervalForSlope(0, 0.9));
                Assert.Throws<CalculationException>(() => line.ConfidenceIntervalAt(1, 0.9));
                Assert.Throws<CalculationException>(() => line.PredictionIntervalAt(1, 0.9));
            }

            foreach (var bend in new[] { 5 * Gap(size), size / 1024, size })
            {
                var line = LinearRegression.Fit(Steps, Bent(size, bend));

                Assert.Equal(-Math.Sqrt(2) / 3, line.TestSlope(0).Statistic, 1e-9);
                Assert.Equal(1 - Math.Sqrt(0.1), line.TestSlopes(..).PValue, 1e-9);
            }
        }
    }

    [Fact]
    public void TestSlopes_WhenTheErrorsHaveAnotherUnit_ThrowsAtTheSameLimit()
    {
        foreach (var error in new[] { 1e-6, 1e6 })
        {
            LinearRegression Fit(double bend) =>
                LinearRegression.Fit(Steps, Bent(1, bend), [error, error, error, error]);

            Assert.Throws<CalculationException>(() => Fit(4 * Gap(1)).TestSlope(0));
            Assert.Equal(-Math.Sqrt(2) / 3, Fit(6 * Gap(1)).TestSlope(0).Statistic, 1e-9);
        }
    }

    [Fact]
    public void ConfidenceIntervalForParameter_WhenTheNoiseIsAFewGaps_ThrowsOnlyBelowTheLimit()
    {
        // a curve compares with its value and its terms. Here both are the size, so the limit is 9 gaps, and the noise
        // is 0.95 times the bend. A search ends near the lowest point and not on it, so leave a gap on each side
        foreach (var size in Sizes)
        {
            NonlinearRegression Fit(double bend) => NonlinearRegression.Fit(
                Steps, Bent(size, bend), (x, p) => p[0] + p[1] * x, [size, 0]);

            Assert.Throws<CalculationException>(() => Fit(0).ConfidenceIntervalForParameter(0, 0.9));
            Assert.Throws<CalculationException>(() => Fit(8 * Gap(size)).ConfidenceIntervalForParameter(0, 0.9));
            Assert.Throws<CalculationException>(() => Fit(8 * Gap(size)).ConfidenceIntervalAt(1, 0.9));
            Assert.Throws<CalculationException>(() => Fit(8 * Gap(size)).PredictionIntervalAt(1, 0.9));

            // for a confidence of 0.6 and 2 degrees of freedom, t = 0.6 * root(2) / root(1 - 0.6^2), and the slope has
            // a standard error of root(0.9 / 5) bends
            foreach (var bend in new[] { 11 * Gap(size), size / 1024, size })
            {
                var interval = Fit(bend).ConfidenceIntervalForParameter(1, 0.6);
                var width = 2 * 0.75 * Math.Sqrt(2) * Math.Sqrt(0.9 / 5) * bend;

                Assert.Equal(width, interval.Upper - interval.Lower, bend < size / 1e6 ? 0.1 * width : 1e-6 * width);
            }
        }
    }

    [Fact]
    public void BayesianFit_WhenTheNoiseIsAFewGaps_ThrowsOnlyBelowTheLimit()
    {
        // it compares what is left per point, root(1.8 / 4) = 0.67 bends, with the mean and the value together, which
        // are 2 * size here. So 9 gaps of noise are 13.4 of the bend
        foreach (var size in Sizes)
        {
            BayesianLinearRegression Fit(double bend) => BayesianLinearRegression.Fit(
                Steps, Bent(size, bend), Normal.FromStandardDeviation(-0.2 * bend, size));

            Assert.Throws<CalculationException>(
                () => BayesianLinearRegression.Fit(Steps, Bent(size, 0), Normal.FromStandardDeviation(0, size)));
            Assert.Throws<CalculationException>(() => Fit(12 * Gap(size)));

            // the prior and the points agree on the slope
            foreach (var bend in new[] { 15 * Gap(size), size / 1024, size })
                Assert.Equal(-0.2 * bend, Fit(bend).Slope(0).Mean, 1e-6 * bend);
        }
    }

    [Fact]
    public void BayesianFit_WhenThePriorIsFarOff_ComparesWithItsRounding()
    {
        // the line of the prior reaches 1.5 * 1e6 from its middle, so noise below 1.5e-9 is lost
        BayesianLinearRegression Fit(double bend) =>
            BayesianLinearRegression.Fit(Steps, Bent(0, bend), Normal.FromStandardDeviation(1e6, 1e6));

        Assert.Throws<CalculationException>(() => Fit(1e-9));
        Assert.Equal(-0.2e-6, Fit(1e-6).Slope(0).Mean, 1e-9);
    }

    [Fact]
    public void RSquared_WhenYVariesByAFewGaps_IsANumberOnlyAboveTheLimit()
    {
        // y is on a line, so it is 1
        foreach (var size in Sizes)
        {
            double RSquared(int gaps) => LinearRegression.Fit(
                [0, 1, 2], [size, size + gaps * Gap(size), size + 2 * gaps * Gap(size)]).RSquared;

            Assert.Equal(double.NaN, RSquared(4));
            Assert.Equal(1, RSquared(5), 1e-9);
        }
    }

    [Fact]
    public void PredictionIntervalAt_WhenErrorsAreAFewGapsApart_TakesThemAsEqual()
    {
        foreach (var size in Sizes)
        {
            PredictionInterval At(int gaps)
            {
                var error = size + gaps * Gap(size);
                var line = LinearRegression.Fit(Steps, Bent(0, size), [size, error, size, size]);

                return line.PredictionIntervalAt(1, 0.9);
            }

            Assert.Equal(At(0).Upper, At(4).Upper, 1e-9 * size);
            Assert.Throws<InvalidOperationException>(() => At(5));
        }
    }

    [Fact]
    public void TestSlopes_WhenPointsLieOnAPlaneWithDecimals_AlwaysThrows()
    {
        // rounding leaves a little noise in every y, and a p-value from that would be made up
        var random = new Random(1);
        foreach (var points in new[] { 4, 10, 200 })
        {
            foreach (var from in new[] { 0, 100, 1e6 })
            {
                var x = Matrix<double>.Create(points, 2, (_, _) => from + random.Next(1000) / 10.0);
                double[] y = [.. Enumerable.Range(0, points).Select(i => 0.1 * x[i, 0] - 2.7 * x[i, 1] + 4.2)];

                Assert.Throws<CalculationException>(() => LinearRegression.Fit(x, y).TestSlopes(..));
            }
        }
    }

    [Fact]
    public void TestSlopes_WhenLargeTermsCancelOnAPlane_Throws()
    {
        // y = 0.7 * first - 0.7 * second is at most 0.7, but has the rounding of terms 1000 times larger
        var random = new Random(1);
        double[] first = [.. Enumerable.Range(0, 20).Select(_ => random.Next(10_000) / 10.0)];
        var x = Matrix<double>.Create(20, 2, (i, j) => first[i] + j * (i % 3 - 1));
        double[] y = [.. Enumerable.Range(0, 20).Select(i => 0.7 * x[i, 0] - 0.7 * x[i, 1])];

        Assert.Throws<CalculationException>(() => LinearRegression.Fit(x, y).TestSlopes(..));
    }

    // ----- inputs that are almost dependent ------

    [Fact]
    public void Fit_WhenTwoInputsDifferByLittle_FindsTheSlopesUntilRoundingHidesThem()
    {
        // a and b are 1 or -1 in every combination, and a * b is at right angles to both and to the ones
        // for y = 5 * second - 3 * first + a * b, with first = a and second = a + apart * b, the slopes are exact
        double[] a = [1, 1, -1, -1, 1, 1, -1, -1];
        double[] b = [1, -1, 1, -1, 1, -1, 1, -1];

        foreach (var unit in new[] { Math.Pow(2, -20), 1, Math.Pow(2, 20) })
        {
            foreach (var (power, from) in new[] { (0, 0.0), (10, 0), (30, 0), (40, 0), (0, 1e6), (20, 1024) })
            {
                var (x, y) = Points(unit, Math.Pow(2, -power), from);
                var line = LinearRegression.Fit(x, y);

                // the slopes lose as many digits as the inputs share: at 2^-40, or 1e-12, about 4 are left
                var tolerance = 1e-14 * Math.Pow(2, power) * (1 + from) + 1e-9;
                Assert.Equal(-3, line.Slopes[0] * unit, tolerance);
                Assert.Equal(5, line.Slopes[1] * unit, tolerance);
            }

            foreach (var (power, from) in new[] { (49, 0.0), (52, 0), (40, 1e6) })
            {
                var (x, y) = Points(unit, Math.Pow(2, -power), from);
                var error = Assert.Throws<CalculationException>(() => LinearRegression.Fit(x, y));
                Assert.Contains("linear combination", error.Message);
            }
        }

        (Matrix<double> X, double[] Y) Points(double unit, double apart, double from) => (
            Matrix<double>.Create(8, 2, (i, j) => unit * (from + a[i] + (j == 1 ? apart * b[i] : 0))),
            [.. a.Zip(b, (p, q) => 2 * p + 5 * apart * q + p * q)]);
    }

    [Fact]
    public void NonlinearFit_WhenTheStartIsFarTooHigh_StillFindsTheCurve()
    {
        // in a * exp(-b * x), b does as much as a is large, so on the way down its effect falls as far as a does
        // from a start of 1e9 times the answer the search does not end, although there is an answer, so 1e8 is the last
        double[] x = [0, 1, 2, 3, 4, 5];
        double[] y = [.. x.Select(at => 3 * Math.Exp(-0.4 * at))];

        foreach (var times in new[] { 1, 1e2, 1e4, 1e6, 1e8 })
        {
            var curve = NonlinearRegression.Fit(x, y, (at, p) => p[0] * Dual.Exp(-p[1] * at), [3 * times, 0.4]);

            Assert.Equal(3, curve.Parameters[0], 1e-9);
            Assert.Equal(0.4, curve.Parameters[1], 1e-9);
        }
    }

    [Fact]
    public void NonlinearFit_WhenAParameterLosesItsEffect_ThrowsOnlyBelowTheLimit()
    {
        // y is the same everywhere, so b = 0. The effect of b is a * x, and falls as far as a does from its start
        foreach (var size in new[] { 1e-6, 1, 1e6 })
        {
            NonlinearRegression Fit(double share) => NonlinearRegression.Fit(
                [-2, -1, 0, 1, 2],
                [.. Enumerable.Repeat(share * size, 5)],
                (x, p) => p[0] * (1 + p[1] * x),
                [size, 0]);

            Assert.Equal(1, Fit(1.1e-14).Parameters[0] / (1.1e-14 * size), 1e-9);
            var error = Assert.Throws<CalculationException>(() => Fit(0.9e-14));
            Assert.Contains("Parameter 1", error.Message);
        }
    }

    [Fact]
    public void NonlinearFit_WhenACurveIsTinyBesideAConstant_ThrowsOnlyBelowTheLimit()
    {
        // doubles just above 1 are 2.2e-16 apart, so a curve of 2e-14 still has nearly 2 digits
        double[] x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        foreach (var rate in new[] { 0.3, 0.5, 0.8, 1.2 })
        {
            NonlinearRegression Fit(double height) => NonlinearRegression.Fit(
                x,
                [.. x.Select(at => height * Math.Exp(-rate * at) + 1)],
                (at, p) => p[0] * Dual.Exp(-p[1] * at) + p[2],
                [1.2 * height, 0.9 * rate, 1]);

            var fit = Fit(2e-14);
            Assert.Equal(1, fit.Parameters[0] / 2e-14, 0.05);
            Assert.Equal(1, fit.Parameters[1] / rate, 0.05);

            var error = Assert.Throws<CalculationException>(() => Fit(2e-16));
            Assert.Contains("cannot be told apart", error.Message);
        }
    }

    [Theory]
    [InlineData(1, 1e13, 1e15)]
    [InlineData(2, 1e6, 1e7)]
    public void NonlinearFit_WhenXIsFarFromZero_FindsTheCurveUntilItsParametersDoTheSame(
        int degree, double near, double far)
    {
        // far from 0, x is nearly the same at every point, and so does nearly what a constant does
        // y = 2 * t or t^2, for the distance t from the first point. The terms of the curve are as large as near, or
        // near^2, and are rounded to 1e-16 of that
        foreach (var range in new[] { 1e-6, 1, 1e6 })
        {
            double[] t = [0, 0.25, 0.5, 0.75, 1];
            NonlinearRegression Fit(double ranges, double[] initial) => NonlinearRegression.Fit(
                [.. t.Select(share => range * (ranges + share))],
                [.. t.Select(share => degree == 1 ? 2 * share : share * share)],
                (x, p) => degree == 1 ? p[0] + p[1] * x : p[0] + p[1] * x + p[2] * x * x,
                initial);

            // the right parameters, 1% off: those of 2 * (x / range - near), or of (x / range - near)^2
            double[] good = degree == 1
                ? [-2 * near * 1.01, 2 / range * 0.99]
                : [near * near * 1.01, -2 * near / range * 0.99, 1.01 / range / range];
            double[] plain = degree == 1 ? [0, 1 / range] : [0, 1 / range, 1 / range / range];

            foreach (var ranges in new[] { 1, near / 1000, near })
            {
                foreach (var initial in new[] { plain, good })
                {
                    var last = Fit(ranges, initial).Parameters[degree] * Math.Pow(range, degree);
                    Assert.Equal(degree == 1 ? 2 : 1, last, 1e-13 + 5e-2 * Math.Pow(ranges / near, degree));
                }
            }

            var error = Assert.Throws<CalculationException>(() => Fit(far, plain));
            Assert.Contains("cannot be told apart", error.Message);
        }
    }

    // ----- yes or no, and counts ------

    [Fact]
    public void LogisticFit_ForEveryAnswerOfSixPeople_ThrowsJustWhereADoseSeparatesThem()
    {
        // a dose separates them if every no is at or below every yes, or the other way round. In order of dose, the
        // yes can start at 5 places. Two of those are between equal doses, where either person can be the first, so
        // there are 7 ways, and 7 the other way round
        double[] doses = [0, 1, 1, 2, 3, 3];

        foreach (var (unit, from) in new[] { (1.0, 0.0), (1e-6, 0), (1e6, 1e10) })
        {
            double[] x = [.. doses.Select(dose => unit * (dose + from))];
            var refused = 0;
            for (var answers = 1; answers < 63; answers++)
            {
                bool[] y = [.. Enumerable.Range(0, 6).Select(i => (answers >> i & 1) == 1)];
                double[] yes = [.. doses.Where((_, i) => y[i])];
                double[] no = [.. doses.Where((_, i) => !y[i])];
                var separates = no.Max() <= yes.Min() || yes.Max() <= no.Min();

                if (separates)
                {
                    refused++;
                    var error = Assert.Throws<CalculationException>(() => LogisticRegression.Fit(x, y));
                    Assert.Contains("separates", error.Message);
                }
                else
                {
                    double[] shares = [.. y.Select(answer => answer ? 1.0 : 0)];
                    AssertMostLikely(x, shares, LogisticRegression.Fit(x, y).Predict);
                }
            }

            Assert.Equal(14, refused);
        }
    }

    [Fact]
    public void PoissonFit_ForEveryChoiceOfZeroTwoOrFourInFiveMonths_ThrowsJustWhereZerosStandApart()
    {
        // the mean at some zeros can fall for ever only if the line may turn: all counts above 0 are in one place, and
        // the zeros are not on both sides of it
        double[] months = [0, 1, 1, 2, 3];

        foreach (var (unit, from) in new[] { (1e-6, 0.0), (1e6, 1e10) })
        {
            double[] x = [.. months.Select(month => unit * (month + from))];
            for (var code = 1; code < 243; code++)
            {
                int[] y = [.. Enumerable.Range(0, 5).Select(i => code / (int)Math.Pow(3, i) % 3 * 2)];
                double[] some = [.. months.Where((_, i) => y[i] > 0).Distinct()];
                double[] none = [.. months.Where((_, i) => y[i] == 0)];
                var separates = some.Length == 1 && (none.All(m => m <= some[0]) || none.All(m => m >= some[0]));

                if (separates)
                {
                    var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, y));
                    Assert.Contains("separates", error.Message);
                }
                else
                {
                    AssertMostLikely(x, [.. y.Select(count => (double)count)], PoissonRegression.Fit(x, y).Predict);
                }
            }
        }
    }

    /// <summary>
    /// The most likely curve is the one where the residuals add up to 0, also times x. Both logs of the likelihood bend
    /// down everywhere, so there is no other.
    /// </summary>
    private static void AssertMostLikely(double[] x, double[] y, Func<double, double> predict)
    {
        double[] residuals = [.. x.Zip(y, (at, value) => value - predict(at))];
        var (mean, reach) = (x.Average(), x.Max() - x.Min());

        Assert.Equal(0, residuals.Sum(), 1e-6);
        Assert.Equal(0, residuals.Zip(x, (residual, at) => residual * (at - mean) / reach).Sum(), 1e-6);
    }

    [Fact]
    public void LogisticFit_WhenYesAndNoOverlapByLittle_IsRightUntilTheOverlapIsRounding()
    {
        // only one no lies above one yes, by the overlap. The smaller it is, the steeper is the curve
        foreach (var unit in new[] { 1e-6, 1, 1e6 })
        {
            double[] X(double overlap) => [.. new[] { 0, 1, 2, 3 + overlap, 3, 4, 5, 6 }.Select(x => unit * x)];
            bool[] y = [false, false, false, false, true, true, true, true];

            var before = 0.0;
            foreach (var overlap in new[] { 1, 0.01, 1e-4, 1e-6, 1e-8, 1e-10, 1e-11 })
            {
                var curve = LogisticRegression.Fit(X(overlap), y);

                AssertMostLikely(X(overlap), [0, 0, 0, 0, 1, 1, 1, 1], curve.Predict);
                Assert.True(curve.Slopes[0] * unit > before, $"{overlap:R} gave {curve.Slopes[0]:R}");
                before = curve.Slopes[0] * unit;
            }

            foreach (var overlap in new[] { 1e-13, 1e-14, 0 })
                Assert.Throws<CalculationException>(() => LogisticRegression.Fit(X(overlap), y));
        }
    }

    [Fact]
    public void PoissonFit_WhenTwoGroupsDifferByAnything_AgreesWithTheFormulas()
    {
        // for two groups of 2 counts, the slope is the log of the ratio of their means, and the square of its standard
        // error 1 / total + 1 / total (the delta method)
        foreach (var first in new[] { 1, 1_000, 1_000_000_000 })
        {
            foreach (var second in new[] { 1, 30, 2_000_000_000 })
            {
                foreach (var (short_, long_) in new[] { (1.0, 1.0), (1e-6, 1e6), (1e6, 1e-6) })
                {
                    var curve = PoissonRegression.Fit(
                        [0, 0, 1, 1], [first, first, second, second], [short_, short_, long_, long_]);
                    var slope = Math.Log((double)second / first) - Math.Log(long_ / short_);

                    Assert.Equal(slope, curve.Slopes[0], 1e-8);
                    Assert.Equal(Math.Log(first / short_), curve.Intercept, 1e-8);
                    Assert.Equal(1, curve.StandardErrorOfSlope(0) / Math.Sqrt(0.5 / first + 0.5 / second), 1e-5);
                }
            }
        }
    }

    [Fact]
    public void AsQuasiPoisson_WhenOneCountIsOneHigher_ThrowsOnlyWhereTheDispersionIsBelowTheLimit()
    {
        // two groups of n equal counts, but for one that is 1 higher. Its group misses its mean by 1 - 1/n once and by
        // 1/n the other times, so dispersion = (1 - 1/n) / mean / (2 * n - 2) = 1 / (2 * n * mean)
        foreach (var (n, count, isAnswered) in new[]
        {
            (2, 1, true), (2, 1_000, true), (2, 1_000_000, true), (50, 1_000_000, true), (2, 1_000_000_000, true),
            (10, 1_000_000_000, false)
        })
        {
            double[] x = [.. Enumerable.Range(0, 2 * n).Select(i => i < n ? 0.0 : 1)];
            int[] y = [count + 1, .. Enumerable.Repeat(count, 2 * n - 1)];
            var curve = PoissonRegression.Fit(x, y);

            if (isAnswered)
                Assert.Equal(1, curve.AsQuasiPoisson().Dispersion * 2 * n * (count + 1.0 / n), 0.02);
            else
                Assert.Throws<CalculationException>(() => curve.AsQuasiPoisson());

            // equal counts have none at all
            Assert.Throws<CalculationException>(
                () => PoissonRegression.Fit(x, [.. x.Select(_ => count)]).AsQuasiPoisson());
        }
    }
}
