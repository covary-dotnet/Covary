using Covary.GaussianProcesses;
using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;

namespace Covary.BayesianOptimization.Tests;

public class ImprovementTests
{
    [Fact]
    public void LogExpected_WhenMeanEqualsBest_IsTheDensityAtZeroTimesTheDeviation()
    {
        // z = 0, so the improvement is 2 * density(0) = 2 / root(2 * pi) = 0.798
        var log = Improvement.LogExpected(new Prediction(Mean: 7, Variance: 4), best: 7);

        Assert.Equal(2 / Math.Sqrt(2 * Math.PI), Math.Exp(log), precision: 12);
    }

    [Theory]
    [InlineData(7, 1, 7.5)]
    [InlineData(7, 0.01, 6.5)]
    [InlineData(-3, 4, 5)]
    [InlineData(0, 100, -20)]
    public void LogExpected_WhenCompared_MatchesTheIntegralOverEveryScore(double mean, double variance, double best)
    {
        // the average of max(score - best, 0). Nothing below best adds to it, and beyond 12 deviations there is no area
        var score = Normal.FromVariance(mean, variance);
        var highest = Math.Max(mean, best) + 12 * score.StandardDeviation;
        var expected = Integral.Between(s => (s - best) * score.Density(s), best, highest);

        var log = Improvement.LogExpected(new Prediction(mean, variance), best);

        Assert.Equal(1, Math.Exp(log) / expected, precision: 8);
    }

    [Theory]
    [InlineData(-29)]
    [InlineData(-31)]
    [InlineData(-60)]
    public void LogExpected_WhenFarBelowTheBest_IsStillRight(double z)
    {
        // improvement = integral of t * density(t - z) over t > 0
        // density(t - z) = density(z) * exp(z * t - t^2 / 2), so density(z), which rounds to 0 at z = -60, can stay
        // outside as a log
        var rest = Integral.Between(t => t * Math.Exp(z * t - t * t / 2), 0, 2);
        var expected = Normal.FromStandardDeviation(0, 1).LogDensity(z) + Math.Log(rest);

        var log = Improvement.LogExpected(new Prediction(Mean: z, Variance: 1), best: 0);

        // it leaves out a share of 15 / z^4, which is 0.00002 at z = -31
        Assert.Equal(expected, log, tolerance: 2e-5);
    }

    [Fact]
    public void LogExpected_WhenTheMeanRises_NeverFalls()
    {
        // the formula changes at z = -30
        double[] logs =
        [
            .. Enumerable.Range(-1000, 2001).Select(i =>
                Improvement.LogExpected(new Prediction(Mean: -30 + i * 1e-8, Variance: 1), best: 0))
        ];

        Assert.Equal(logs.Order(), logs);
    }

    [Fact]
    public void LogExpected_WhenThereIsNoUncertainty_IsTheImprovementItself()
    {
        Assert.Equal(Math.Log(2), Improvement.LogExpected(new Prediction(9, 0), best: 7), precision: 12);
        Assert.Equal(double.NegativeInfinity, Improvement.LogExpected(new Prediction(6, 0), best: 7));
    }
}
