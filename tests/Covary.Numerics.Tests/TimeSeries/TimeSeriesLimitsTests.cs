using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using Covary.Numerics.TimeSeries;

namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>Both sides of what forecasts, Kalman filters and the Ljung-Box test accept, in any units.</summary>
public class TimeSeriesLimitsTests
{
    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Fit_WhenAScatterIsATrillionthOfTheRise_TellsItFromRounding(double unit)
    {
        // a line from 0 to 100 with a scatter to both sides in turn, which a regression misses by almost all of it
        ExponentialSmoothing Fit(double scatter) => ExponentialSmoothing.Fit(
            [.. Enumerable.Range(0, 11).Select(i => unit * (10 * i + (i % 2 == 0 ? scatter : -scatter)))], trend: true);

        Assert.Equal(10 * unit, Fit(1.5e-10).Trend, 1e-9 * unit);
        Assert.Throws<CalculationException>(() => Fit(0.7e-10));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(-1e6)]
    public void Fit_WhenAScatterIsAFewLastDigits_TellsItFromRounding(double unit)
    {
        // doubles near 1e10 are 1.9e-6 apart, and 1e-15 of 1e10 is 1e-5
        ExponentialSmoothing Fit(double scatter) => ExponentialSmoothing.Fit(
            [.. Enumerable.Range(0, 11).Select(i => unit * (1e10 + (i % 2 == 0 ? scatter : -scatter)))]);

        Assert.Equal(1e10, Fit(1.6e-5).Predict(1) / unit, 3e-5);
        Assert.Throws<CalculationException>(() => Fit(0.6e-5));
    }

    [Fact]
    public void Fit_WhenAPeriodIsTheLongest_NeedsTwoOfIt()
    {
        Assert.Throws<ArgumentOutOfRangeException>("period", () => ExponentialSmoothing.Fit(new double[200], 61));

        // 60 is allowed, and then the number of values is wrong, or that they never change
        Assert.Throws<ArgumentException>("values", () => ExponentialSmoothing.Fit(new double[119], 60));
        Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit(new double[120], 60));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Update_WhenTheStartIsATrillionTimesLessSure_AnswersJustBelowThat(double unit)
    {
        // almost nothing was known, so the reading decides, and its variance is what is left
        KalmanFilter Follow(double ratio)
        {
            var filter = new KalmanFilter([0], ratio * unit * unit * One);
            filter.Update([5 * unit], One, unit * unit * One);
            return filter;
        }

        var level = Follow(0.9e12);
        Assert.Equal(5, level.Mean[0] / unit, 1e-10);
        Assert.Equal(1, level.Covariance[0, 0] / unit / unit, 1e-10);
        Assert.Throws<CalculationException>(() => Follow(1.1e12));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Filter_WhenTheHalvesOfACovarianceDiffer_AllowsSixMillionths(double unit)
    {
        // the second value has its own unit. The cube root of epsilon is 6.06e-6
        Matrix<double> WithHalves(double difference) =>
            Matrix<double>.From([[1, (0.5 + difference) * unit], [0.5 * unit, unit * unit]]);

        Assert.Equal([1, 2], new KalmanFilter([1, 2], WithHalves(6e-6)).Mean.ToArray());
        Assert.Throws<ArgumentException>("covariance", () => new KalmanFilter([1, 2], WithHalves(6.1e-6)));
    }

    [Fact]
    public void Smooth_WhenAVarianceIsAlmostTooSmallForADouble_StillLearnsFromLaterReadings()
    {
        // a start of 0 and a reading of 1e-150 that is as sure, so half of it, with half of the variance
        const double variance = 2e-300;
        var still = new KalmanSmoother([0], variance * One);
        still.Predict(One, 0 * One);
        still.Update([1e-150], One, variance * One);

        var (mean, covariance) = still.Smooth()[0];

        Assert.Equal(0.5, mean[0] / 1e-150, 1e-12);
        Assert.Equal(0.5, covariance[0, 0] / variance, 1e-12);
    }

    [Theory]
    [InlineData(-20)]
    [InlineData(0)]
    [InlineData(20)]
    public void LjungBox_WhenValuesDifferInTheLastDigits_NeedsAThousandTrillionthOfTheMean(int power)
    {
        // a power of 2 keeps the gaps exact. About a millionth, 1 and a million
        var unit = Math.Pow(2, power);

        // two values in turn, m gaps between doubles apart, have a standard deviation of m / 2 gaps
        double Q(int m, int count, int lags)
        {
            var gap = Math.BitIncrement(1) - 1;
            double[] values = [.. Enumerable.Range(0, count).Select(i => unit * (1 + i % 2 * m * gap))];
            return HypothesisTest.LjungBox(values, lags).Statistic;
        }

        // 1.1e-15 and 0.9e-15 of the mean
        // the autocorrelation at lag k is (n - k) / n in size, so Q = (n + 2) / n * sum_k(n - k) = 1.2 * (9 + 8)
        Assert.Equal(20.4, Q(10, count: 10, lags: 2), 1e-9);
        Assert.Throws<CalculationException>(() => Q(8, count: 10, lags: 2));

        // the most lags are one less than the values: 6/4 * (3 + 2 + 1)
        Assert.Equal(9, Q(1000, count: 4, lags: 3), 1e-9);
    }

    private static Matrix<double> One { get; } = Matrix<double>.Identity(1);
}
