using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// How little values may vary before a Fit refuses them. On each side of every limit there is a sample whose answer is
/// known: just inside it must be found, and just outside it is refused.
/// </summary>
public class FitLimitTests
{
    // the gap between 1 and the next double. Up to 4 such steps are taken for rounding, because the limit is 1e-15
    private const double Step = 2.220446049250313e-16;

    // powers of 2 near 1e-6, 1 and 1e6, so that a value a few steps away from them is not rounded
    private static readonly double[] Units = [Math.ScaleB(1, -20), 1, Math.ScaleB(1, 20)];

    [Fact]
    public void Fit_WhenTwoValuesAreFiveRoundingStepsApart_FindsTheirSpread() =>
        Assert.All(Units, unit =>
        {
            // two values at the same distance d on both sides of the unit have a standard deviation of d
            const double Share = 5 * Step;
            double[] values = [unit * (1 - Share), unit * (1 + Share)];

            AssertClose(unit, Normal.Fit(values).Mean);
            AssertClose(unit * Share * (unit * Share), Normal.Fit(values).Variance);
            AssertClose(unit * Share, Laplace.Fit(values).Scale);

            // 1 / shape is the average of (x - mean)^2 / (mean^2 * x)
            AssertClose(unit / (Share * Share), InverseGaussian.Fit(values).Shape);

            // the shape is 1 divided by the average of log(x / min), and log(1 + 2 * share) is 2 * share here
            AssertClose(1 / Share, Pareto.Fit(values, min: values[0]).Shape);

            var points = MultivariateNormal.Fit(Matrix(values));
            AssertClose(unit * Share * (unit * Share), points.Covariance[0, 0]);
        });

    [Fact]
    public void Fit_WhenTwoValuesAreFourRoundingStepsApart_TakesThatForRounding() =>
        Assert.All(Units, unit =>
        {
            const double Share = 4 * Step;
            double[] values = [unit * (1 - Share), unit * (1 + Share)];

            AssertRefused("values do not vary enough", () => Normal.Fit(values));
            AssertRefused("values do not vary enough", () => Laplace.Fit(values));
            AssertRefused("values do not vary enough", () => InverseGaussian.Fit(values));
            AssertRefused("so close to it that no shape is large enough", () => Pareto.Fit(values, min: values[0]));
            AssertRefused("points do not vary enough", () => MultivariateNormal.Fit(Matrix(values)));
        });

    [Fact]
    public void Fit_WhenTheLogsOfTwoValuesAreCloseTogether_RefusesUpToTheRoundingOfALog()
    {
        // at 1 the log of 1 + d is d, so a log-normal has the limit of a normal
        const double Inside = 5 * Step;
        AssertClose(Inside * Inside, LogNormal.Fit([1 - Inside, 1 + Inside]).Log.Variance);
        AssertRefused("values do not vary enough", () => LogNormal.Fit([1 - 4 * Step, 1 + 4 * Step]));

        // for logs of -d and 0, both equations of a Weibull hold at a shape of c / d, where c * tanh(c / 2) = 2
        // its limit is on the average of the logs, d / 2
        const double C = 2.3993572805154676;
        AssertClose(C / (9.5 * Step), Weibull.Fit([1 - 9.5 * Step, 1]).Shape);
        AssertRefused("values do not vary enough", () => Weibull.Fit([1 - 9 * Step, 1]));

        // logs near 14 have larger gaps, and the limit grows with them. A spread of 40 steps is under 1e-15 of 14
        // just inside it an answer keeps only 1 or 2 digits, so here is one with more
        Assert.All(new[] { Units[0], Units[2] }, unit =>
        {
            double[] tooClose = [unit * (1 - 40 * Step), unit * (1 + 40 * Step)];
            AssertRefused("values do not vary enough", () => LogNormal.Fit(tooClose));
            AssertRefused("values do not vary enough", () => Weibull.Fit(tooClose));

            const double Share = 1e-9;
            Assert.Equal(1, LogNormal.Fit([unit * (1 - Share), unit * (1 + Share)]).Log.Variance / 1e-18, 1e-5);
            Assert.Equal(1, Weibull.Fit([unit * (1 - Share), unit * (1 + Share)]).Shape / (C / 2e-9), 1e-5);
        });
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void GammaFit_WhenValuesVaryByAboutAHundredthOfAPercent_HasItsLimitThere(double unit)
    {
        // the shape is about (mean / standard deviation)^2, and the limit is 1e8. The value is from mpmath
        const double Shape = 98029604.607;
        var gamma = Gamma.Fit([unit * (1 - 1.01e-4), unit * (1 + 1.01e-4)]);

        Assert.Equal(1, gamma.Shape / Shape, 1e-6);
        Assert.Equal(unit, gamma.Mean, 1e-12 * unit);
        AssertRefused(
            "values do not vary enough to fit a gamma", () => Gamma.Fit([unit * (1 - 9.9e-5), unit * (1 + 9.9e-5)]));
    }

    [Theory]
    [InlineData(1e-6, 1e-10, 98029506.58, 98029408548180.0)]
    [InlineData(0.5, 3.55e-5, 97232300.08, 97232300.08)]
    [InlineData(1 - 1e-6, 1e-10, 98029435431868.0, 98029533.46)]
    public void BetaFit_WhenBothSettingsReachAHundredMillion_HasItsLimitThere(
        double middle, double distance, double a, double b)
    {
        // the smaller setting is about (smaller of mean and 1 - mean)^2 / variance, and a half of that in the middle
        // expected values are from mpmath
        var beta = Beta.Fit([middle - 1.01 * distance, middle + 1.01 * distance]);

        Assert.Equal(1, beta.A / a, 1e-5);
        Assert.Equal(1, beta.B / b, 1e-5);
        AssertRefused(
            "values do not vary enough to fit a beta",
            () => Beta.Fit([middle - 0.99 * distance, middle + 0.99 * distance]));
    }

    [Fact]
    public void ExponentialFit_WhenTheMeanIsTooCloseToZero_RefusesOnlyIfNoDoubleIsTheRate()
    {
        // the largest double is 1.8e308, so the smallest mean is 5.6e-309
        Assert.Equal(1 / 5.6e-309, Exponential.Fit([0, 1.12e-308]).Rate, 1e295);
        AssertRefused("no rate is large enough", () => Exponential.Fit([0, 1.1e-308]));
    }

    [Fact]
    public void Fit_WhenCountsAreAtTheLargestMean_StillFinds()
    {
        Assert.Equal(1e9, Poisson.Fit([999_999_999, 1_000_000_001]).Mean);
        AssertRefused(
            "counts are 1000000001 on average, but must be at most 1000000000",
            () => Poisson.Fit([1_000_000_000, 1_000_000_002]));

        Assert.Equal(2e-8, Geometric.Fit([1, 99_999_999]).SuccessProbability);
        AssertRefused(
            "trials are 50000001 on average, but must be at most 50000000", () => Geometric.Fit([1, 100_000_001]));
    }

    [Theory]
    [InlineData(0.95, 1, -0.977222446, 0.974051686)]
    [InlineData(-10, -10.5, 9.766604950, 10.446509649)]
    public void GeneralizedParetoFit_WhenTheShapeNearsMinusOneOrTen_HasItsLimitThere(
        double power, double tooFar, double shape, double scale)
    {
        // evenly spread quantiles of a distribution with a shape of minus the power. The fit comes out a little further
        // from 0. Expected values are from a scan of the likelihood over every shape, which finds no other top
        var fit = GeneralizedPareto.Fit(Powers(power), threshold: 0);

        Assert.Equal(1, fit.Shape / shape, 1e-6);
        Assert.Equal(1, fit.Scale / scale, 1e-6);
        AssertRefused("no most likely shape", () => GeneralizedPareto.Fit(Powers(tooFar), threshold: 0));

        static double[] Powers(double power)
        {
            // so close to -1, few values have no most likely shape
            var count = power > 0 ? 200 : 20;
            return [.. Enumerable.Range(0, count).Select(i => Math.Abs(1 - Math.Pow((i + 0.5) / count, power)))];
        }
    }

    [Fact]
    public void GeneralizedExtremeValueFit_WhenTheShapeNearsMinusOneOrIsLarge_HasItsLimitAtTheFirst()
    {
        // the same, with quantiles of (-log(p))^power, which has a shape of minus the power
        var bounded = GeneralizedExtremeValue.Fit(Powers(0.95));
        var heavy = GeneralizedExtremeValue.Fit(Powers(-7));

        Assert.Equal(-0.978125502, bounded.Shape, 1e-6);
        Assert.Equal(0.957688640, bounded.Scale, 1e-6);
        Assert.Equal(7.350543605, heavy.Shape, 1e-5);
        Assert.Equal(6.540133306, heavy.Scale, 1e-5);
        AssertRefused("no most likely shape", () => GeneralizedExtremeValue.Fit(Powers(1)));

        static double[] Powers(double power) =>
            [.. Enumerable.Range(0, 100).Select(i => -Math.Sign(power) * Math.Pow(-Math.Log((i + 0.5) / 100), power))];
    }

    [Fact]
    public void Fit_WhenTheRangeIsFiveRoundingSteps_IsTheFitOfWholeSteps()
    {
        // how often each number of steps comes up. The answers for whole numbers are from the same scan
        double[] excesses = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 4, 5];
        double[] highest = [1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6];

        Assert.All(Units, unit =>
        {
            var pareto = GeneralizedPareto.Fit(Above(unit, excesses), threshold: unit);
            Assert.Equal(-0.474800346, pareto.Shape, 1e-6);
            Assert.Equal(2.685556219, pareto.Scale / (unit * Step), 1e-5);

            var extreme = GeneralizedExtremeValue.Fit(Above(unit, highest));
            Assert.Equal(-0.073110040, extreme.Shape, 1e-6);
            Assert.Equal(1.133324232, extreme.Scale / (unit * Step), 1e-5);

            AssertRefused("so close to it that no scale fits", () => GeneralizedPareto.Fit(
                Above(unit, [.. excesses.Select(steps => Math.Min(steps, 4))]), threshold: unit));
            AssertRefused("values do not vary enough", () => GeneralizedExtremeValue.Fit(
                Above(unit, [.. highest.Select(steps => Math.Min(steps, 5))])));
            AssertRefused("values do not vary enough", () => GeneralizedExtremeValue.FitGumbel([unit, unit]));
        });

        static double[] Above(double unit, double[] steps) => [.. steps.Select(count => unit * (1 + count * Step))];
    }

    private static Matrix<double> Matrix(double[] column) =>
        Matrix<double>.Create(column.Length, 1, (i, _) => column[i]);

    private static void AssertClose(double expected, double actual) => Assert.Equal(1, actual / expected, 1e-14);

    private static void AssertRefused(string reason, Func<object> fit) =>
        Assert.Contains(reason, Assert.Throws<CalculationException>(fit).Message);
}
