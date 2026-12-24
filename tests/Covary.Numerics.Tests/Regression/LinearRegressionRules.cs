using Covary.Numerics.Arithmetic;
using Covary.Numerics.Regression;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

public class LinearRegressionRules
{
    [Fact]
    public void Fit_InAnyUnits_AgreesWithTheLineInFractions() =>
        Property.ForAll(HardSeries.Draw(shortest: 3), HardNumbers.Offset, HardNumbers.Unit, (series, start, step) =>
        {
            Property.Cover(Math.Abs(series.Level) >= 1e6 || Math.Abs(start) >= 1e6, 20, "small beside large");
            Property.Cover(series.Jump != 0 && series.JumpAt < series.Noise.Length, 15, "a jump");
            Property.Cover(series.Noise.Length >= 50, 10, "50 values or more");
            var y = series.Values();
            double[] x = [.. y.Select((_, i) => step * (start + i))];

            var line = LinearRegression.Fit(x, y);

            // sums of (x - mean of x)^2 and so on, times n. Fractions have no rounding, however large the start is
            var (xx, xy, yy) = (Sum(x, x), Sum(x, y), Sum(y, y));
            var slope = (xy / xx).ToDouble();
            var variance = ((yy - xy * xy / xx) / (y.Length * (y.Length - 2L))).ToDouble();

            // an error in the units of the points: how far they spread in y, for each spread in x
            var (spreadX, spreadY) = (Math.Sqrt(xx.ToDouble()), Math.Sqrt(yy.ToDouble()));
            Assert.Equal(slope, line.Slopes[0], 1e-9 * spreadY / spreadX);
            Assert.Equal(Math.Sqrt(variance), line.ResidualStandardDeviation, 1e-9 * spreadY);
        }).CheckOn(150);

    /// <summary>
    /// n * sum(a_i * b_i) - sum(a_i) * sum(b_i), which is n * sum((a_i - mean of a) * (b_i - mean of b)).
    /// </summary>
    private static Fraction Sum(double[] a, double[] b)
    {
        Fraction products = 0, sumA = 0, sumB = 0;
        for (var i = 0; i < a.Length; i++)
        {
            var (p, q) = ((Fraction)a[i], (Fraction)b[i]);
            (products, sumA, sumB) = (products + p * q, sumA + p, sumB + q);
        }

        return a.Length * products - sumA * sumB;
    }
}
