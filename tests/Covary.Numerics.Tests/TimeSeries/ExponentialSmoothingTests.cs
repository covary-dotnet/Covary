using System.Numerics.Tensors;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using Covary.Numerics.TimeSeries;

namespace Covary.Numerics.Tests.TimeSeries;

public class ExponentialSmoothingTests
{
    // quarterly visitor nights in Australia, 2005 to 2015, in millions, from Hyndman and Athanasopoulos,
    // Forecasting: Principles and Practice, 2nd edition, section 7.3, with the digits that statsmodels lists
    private static readonly double[] Visitors =
    [
        42.20566386, 24.64917133, 32.66733514, 37.25735401, 45.24246027, 29.35048127, 36.34420728, 41.78208136,
        49.27659843, 31.27540139, 37.85062549, 38.83704413, 51.23690034, 31.83855162, 41.32342126, 42.79900337,
        55.70835836, 33.40714492, 42.31663797, 45.15712257, 59.57607996, 34.83733016, 44.84168072, 46.97124960,
        60.01903094, 38.37117851, 46.97586413, 50.73379646, 61.64687319, 39.29956937, 52.67120908, 54.33231689,
        66.83435838, 40.87118847, 51.82853579, 57.49190993, 65.25146985, 43.06120822, 54.76075713, 59.83447494,
        73.25702747, 47.69662373, 61.09776802, 66.05576122
    ];

    // the yearly flow of the Nile at Aswan, 1871 to 1970, from Durbin and Koopman,
    // Time Series Analysis by State Space Methods
    private static readonly double[] Nile =
    [
        1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140, 995, 935, 1110, 994, 1020, 960, 1180, 799,
        958, 1140, 1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840, 874, 694, 940, 833, 701, 916,
        692, 1020, 1050, 969, 831, 726, 456, 824, 702, 1120, 1100, 832, 764, 821, 768, 845, 864, 862, 698,
        845, 744, 796, 1040, 759, 781, 865, 845, 944, 984, 897, 822, 1010, 771, 676, 649, 846, 812, 742, 801,
        1040, 860, 874, 848, 890, 744, 749, 838, 1050, 918, 986, 797, 923, 975, 815, 1020, 906, 901, 1170,
        912, 746, 919, 718, 714, 740
    ];

    [Fact]
    public void Fit_WhenValuesOnlyScatter_ForecastsTheMeanAsByHand()
    {
        // nothing is learned from these, as each miss is followed by one on the other side: the forecast is the mean, 5
        // the six squares add up to 6. Less one for the mean and one for the weight of the level, that is 6 / 4 = 1.5
        // a new value has that variance, and the mean of 6 has a sixth of it, also for each value of a sum
        var fit = ExponentialSmoothing.Fit([4, 6, 4, 6, 4, 6]);
        const double t = 2.776445105; // Student's t with 4 degrees of freedom, 97.5%, from a table

        Assert.Equal(5, fit.Predict(1), 1e-12);
        Assert.Equal(0, fit.Trend);
        AssertInterval(5, t * Math.Sqrt(1.5 * (1 + 1 / 6.0)), fit.PredictionIntervalAt(1, 0.95));
        AssertInterval(5, t * Math.Sqrt(1.5 * (1 + 1 / 6.0)), fit.PredictionIntervalAt(9, 0.95));
        AssertInterval(15, t * Math.Sqrt(1.5 * (3 + 9 / 6.0)), fit.PredictionIntervalForSum(3, 0.95));
    }

    [Fact]
    public void Predict_WhenGivenVisitorNights_AgreesWithTheBook()
    {
        // table 7.4 of the book, for 2016 and 2017. Its weights come from plain maximum likelihood, so ours differ a
        // little, and the range of a year ahead is about 7 each way
        double[] book = [76.10, 51.60, 63.97, 68.37, 78.90, 54.41, 66.77, 71.18];

        var fit = ExponentialSmoothing.Fit(Visitors, period: 4, trend: true);

        Assert.All(book, (expected, i) => Assert.Equal(expected, fit.Predict(i + 1), 0.2));
        Assert.Equal(0.70, fit.Trend, 0.01);
        Assert.Equal(1.763, Math.Sqrt(fit.Residuals.SquaredNorm / 44), 0.005);
    }

    [Fact]
    public void Predict_WhenThereIsNoSeason_AgreesWithTheBook()
    {
        // oil from Saudi Arabia, 1996 to 2013, in millions of tonnes, from section 7.1 of the same book
        double[] oil =
        [
            445.36, 453.20, 454.41, 422.38, 456.04, 440.39, 425.19, 486.21, 500.43, 521.28, 508.95, 488.89, 509.87,
            456.72, 473.82, 525.95, 549.83, 542.34
        ];

        var fit = ExponentialSmoothing.Fit(oil);

        Assert.Equal(542.68, fit.Predict(1), 0.1);
        Assert.Equal(fit.Predict(1), fit.Predict(5));
        Assert.Equal(28.12, Math.Sqrt(fit.Residuals.SquaredNorm / 18), 0.05);
    }

    [Fact]
    public void PredictionInterval_WhenTheNileDrifts_AgreesWithAKalmanFilter()
    {
        // the same model as a state: a level that moves by a random step, and a reading of it with an error. The book
        // has variances of 1469.1 and 15099. The filter takes those as known, so its range is a little narrower
        const double step = 1469.1, error = 15099;
        var one = Matrix<double>.Identity(1);
        var filter = new KalmanFilter([1000], one * 1e7);
        foreach (var flow in Nile)
        {
            filter.Update([flow], one, one * error);
            filter.Predict(one, one * step);
        }

        var fit = ExponentialSmoothing.Fit(Nile);

        Assert.Equal(filter.Mean[0], fit.Predict(1), 0.1);
        Assert.Equal(1, HalfOf(fit, 1) / (1.96 * Math.Sqrt(filter.Covariance[0, 0] + error)), 0.03);

        // in a sum of 10, the level of today counts 10 times, and the random step before value i counts 11 - i times
        var steps = Enumerable.Range(1, 9).Sum(i => i * i);
        var variance = 100 * filter.Covariance[0, 0] + steps * step + 10 * error;
        var sum = fit.PredictionIntervalForSum(10, 0.95);
        Assert.Equal(1, (sum.Upper - sum.Lower) / 2 / (1.96 * Math.Sqrt(variance)), 0.03);

        static double HalfOf(ExponentialSmoothing fit, int at) =>
            (fit.PredictionIntervalAt(at, 0.95).Upper - fit.PredictionIntervalAt(at, 0.95).Lower) / 2;
    }

    [Fact]
    public void Fit_WhenNothingDrifts_IsARegressionWithSeasons()
    {
        // each value misses to the other side of the one before, and of the same quarter a year before. So nothing is
        // learned on the way, and each quarter has its own mean
        double[] quarters = [20, 5, 11, 14];
        var values = Enumerable.Range(0, 20).Select(i => quarters[i % 4] + ((i + i / 4) % 2 == 0 ? 1.0 : -1)).ToArray();
        double[] Row(int i) => [.. Enumerable.Range(1, 3).Select(quarter => i % 4 == quarter ? 1.0 : 0)];
        var means = LinearRegression.Fit(Matrix<double>.From([.. Enumerable.Range(0, 20).Select(Row)]), values);

        var fit = ExponentialSmoothing.Fit(values, period: 4);

        Assert.Equal(0, fit.Trend);

        // two weights were fitted too, so 2 fewer degrees of freedom are left
        var degrees = means.DegreesOfFreedom;
        var wider = Math.Sqrt(degrees / (degrees - 2.0))
                    * new StudentT(degrees - 2).Quantile(0.975) / new StudentT(degrees).Quantile(0.975);
        foreach (var step in new[] { 1, 3, 30 })
        {
            var expected = means.PredictionIntervalAt(Row(19 + step), 0.95);
            var half = wider * (expected.Upper - expected.Lower) / 2;
            AssertInterval(means.Predict(Row(19 + step)), half, fit.PredictionIntervalAt(step, 0.95));
        }
    }

    [Fact]
    public void Trend_WhenSalesGrow_IsTheirGrowthOnlyIfAskedFor()
    {
        var random = new Random(1);
        double[] sales = [.. Enumerable.Range(0, 60)
            .Select(i => 100 + 0.5 * i + 8 * Math.Sin(i * Math.PI / 6) + random.NextDouble())];

        Assert.Equal(0.5, ExponentialSmoothing.Fit(sales, period: 12, trend: true).Trend, 0.05);

        var level = ExponentialSmoothing.Fit(sales, period: 12);
        Assert.Equal(0, level.Trend);
        Assert.Equal(level.Predict(1), level.Predict(13)); // the same month a year later
    }

    [Fact]
    public void Aicc_WhenValuesOnlyScatter_IsAsByHand()
    {
        // the squares add up to 6, and k = 3 numbers were fitted: the level, its weight and the size of the errors
        // so 6 * log(6 / 6) + 2 * 3 + 2 * 3 * 4 / (6 - 3 - 1) = 0 + 6 + 12
        // the best weight is 0, and the search may stop a little above it
        Assert.Equal(18, ExponentialSmoothing.Fit([4, 6, 4, 6, 4, 6]).Aicc(), 0.001);
    }

    [Theory]
    [InlineData(2, false, 7)]
    [InlineData(3, false, 8)]
    [InlineData(4, false, 9)]
    [InlineData(2, true, 9)]
    [InlineData(4, true, 11)]
    public void Aicc_WhenThereAreTooFewValues_SaysHowManyItNeeds(int period, bool hasTrend, int fewest)
    {
        // k is the period + 3, for a level and each other month, two weights and the size of the errors. A trend has a
        // start and a weight more. And n - k - 1 has to be above 0
        double[] values = [3, 5, 4, 8, 2, 6, 5, 9, 4, 7, 5];

        Assert.True(double.IsFinite(ExponentialSmoothing.Fit(values[..fewest], period, hasTrend).Aicc()));
        var fit = ExponentialSmoothing.Fit(values[..(fewest - 1)], period, hasTrend);
        var error = Assert.Throws<InvalidOperationException>(() => fit.Aicc());
        Assert.Equal($"Aicc needs at least {fewest} values for this fit, but there are {fewest - 1}", error.Message);
    }

    [Fact]
    public void Aicc_WhenAShortSeriesRisesUnevenly_CountsWhatATrendCosts()
    {
        // from a search over every weight, in SmoothingModel. A trend fits these closer, and wins if the price leaves
        // out the unknown start
        double[] values = [11, 11, 15, 18, 18, 18, 18, 23, 18, 23, 20, 22];

        Assert.Equal(33.624, ExponentialSmoothing.Fit(values).Aicc(), 0.001);
        Assert.Equal(36.286, ExponentialSmoothing.Fit(values, trend: true).Aicc(), 0.001);
    }

    [Fact]
    public void Aicc_WhenYearsRiseSteadily_IsLowerWithATrend()
    {
        double[] years = [100, 111, 119, 130, 141, 149, 160, 170];

        Assert.True(ExponentialSmoothing.Fit(years, trend: true).Aicc() < ExponentialSmoothing.Fit(years).Aicc());
        var six = ExponentialSmoothing.Fit(years[..6], trend: true);
        Assert.StartsWith("Aicc needs at least 7", Assert.Throws<InvalidOperationException>(() => six.Aicc()).Message);
    }

    [Fact]
    public void Aicc_WhenQuartersRiseUnevenly_FindsTheTrend()
    {
        // both are from SmoothingModel. At the weights of the forecasts they are 52.38 and 56.47, the other way round
        double[] quarters = [12, 15, 21, 18, 18, 21, 26, 20, 19, 28, 32, 25, 22, 32, 34, 30, 28, 34, 38];

        Assert.Equal(52.309, ExponentialSmoothing.Fit(quarters, period: 4).Aicc(), 0.001);
        Assert.Equal(48.341, ExponentialSmoothing.Fit(quarters, period: 4, trend: true).Aicc(), 0.001);
    }

    [Fact]
    public void Aicc_WhenTheTrendStaysTheSame_IsAsByHand()
    {
        // with a level weight of 1 and a trend weight of 0, each forecast is the last value and the average step, 1.9.
        // The 20 steps miss that by squares that add up to 164 - 20 * 1.9^2 = 91.8, and k = 5 numbers were fitted
        double[] values = [1, 1, 4, 8, 13, 18, 22, 23, 25, 30, 31, 31, 30, 30, 32, 33, 33, 38, 37, 40, 39];

        var expected = 21 * Math.Log(91.8 / 21) + 2 * 5 + 2 * 5 * 6 / 15.0;
        Assert.Equal(expected, ExponentialSmoothing.Fit(values, trend: true).Aicc(), 0.001);
    }

    [Fact]
    public void Aicc_WhenTheLowestGridPointLeadsToAnotherValley_IsAsByHand()
    {
        // the same weights are best here. The steps add up to 16 and their squares to 40, so the 18 steps miss their
        // average by squares that add up to 40 - 16^2 / 18. A search from the lowest grid point alone ends 0.8 higher
        double[] values = [2, 4, 6, 5, 4, 6, 7, 9, 10, 10, 9, 8, 8, 9, 11, 13, 15, 17, 18];

        var expected = 19 * Math.Log((40 - 256 / 18.0) / 19) + 2 * 5 + 2 * 5 * 6 / 13.0;
        Assert.Equal(expected, ExponentialSmoothing.Fit(values, trend: true).Aicc(), 0.001);
    }

    [Fact]
    public void Aicc_WhenAWeightOfZeroIsBest_IsAsByHand()
    {
        // 30 of the 48 values are 1, so they miss their mean by squares that add up to 30 - 30^2 / 48
        double[] values =
        [
            1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1,
            1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1
        ];

        var expected = 48 * Math.Log((30 - 30 * 30 / 48.0) / 48) + 2 * 3 + 2 * 3 * 4 / 44.0;
        Assert.Equal(expected, ExponentialSmoothing.Fit(values).Aicc(), 0.001);
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(2, 0)]
    [InlineData(10, 0)]
    [InlineData(1e-6, 0)]
    [InlineData(1e6, 0)]
    [InlineData(1, 1e10)]
    public void Aicc_WhenTwoSetsOfWeightsFitAboutAsWell_IsTheSameInEveryUnit(double unit, double constant)
    {
        // two years of months. Rounding decides which weights the forecasts get, and Aicc may not depend on that
        // in another unit each log(sum / n) is 2 * log(unit) higher. The number is from SmoothingModel
        double[] months = [-1, -1, 0, 0, 3, 2, 0, 0, 1, 0, -2, -1, 0, -1, 0, 0, -1, 0, 1, 1, 3, 1, 1, 3];
        double[] values = [.. months.Select(value => constant + unit * value)];

        var aicc = ExponentialSmoothing.Fit(values, period: 12, trend: true).Aicc();

        Assert.Equal(129.445, aicc - 2 * 24 * Math.Log(unit), 0.001);
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(4, false)]
    [InlineData(4, true)]
    public void Aicc_WhenComparedWithEveryWeightOnAGrid_IsTheLowest(int period, bool hasTrend)
    {
        var random = new Random(5);
        var steps = period > 1 && hasTrend ? 10 : 20; // three weights need a coarser grid, or it takes seconds
        double[] shares = [.. Enumerable.Range(0, steps + 1).Select(i => (double)i / steps)];
        for (var trial = 0; trial < 10; trial++)
        {
            var (n, height, drift) = (random.Next(12, 24), 0.0, random.Next(4));
            double[] values = [.. Enumerable.Range(0, n).Select(i =>
            {
                height += 1 + drift * (random.NextDouble() - 0.5);
                return Math.Round(height + 5 * (i % period) + 4 * random.NextDouble());
            })];
            var k = hasTrend ? period + 4 : period + 2; // the start, the weights and the size of the errors
            if (period > 1) k++;

            var lowest = (
                from level in shares
                from trend in hasTrend ? shares : [0]
                from season in period == 1 ? [0] : shares
                select CostAndForecast(values, period, hasTrend, [level, trend, season], isRestricted: false).Cost)
                .Min();
            var onGrid = lowest - n * Math.Log(n) + 2.0 * k * n / (n - k - 1);

            // the best weights lie between those of the grid, so it can only be a little lower
            var aicc = (period == 1
                ? ExponentialSmoothing.Fit(values, hasTrend)
                : ExponentialSmoothing.Fit(values, period, hasTrend)).Aicc();
            Assert.InRange(aicc, onGrid - 0.2, onGrid + 1e-4);
        }
    }

    [Fact]
    public void Fit_WhenEightQuartersRise_NeedsANinthForATrendAndASeason()
    {
        double[] quarters = [10, 21, 29, 42, 50, 61, 69, 82, 91];

        // a level, 3 quarters, a trend and 3 weights are 8 numbers, so 8 values would leave no error to judge by
        var error = Assert.Throws<ArgumentException>(
            "values", () => ExponentialSmoothing.Fit(quarters[..8], period: 4, trend: true));
        Assert.StartsWith("At least 9 values are required with a trend, but there are 8", error.Message);

        Assert.Equal(10, ExponentialSmoothing.Fit(quarters, period: 4, trend: true).Trend, 0.5);
        Assert.Equal(10, ExponentialSmoothing.Fit(quarters[..8], trend: true).Trend, 0.5);
        Assert.Equal(0, ExponentialSmoothing.Fit(quarters[..8], period: 4).Trend);
    }

    [Theory]
    [InlineData(1, 5)]
    [InlineData(4, 9)]
    public void PredictionIntervalAt_WhenATrendHasTheFewestValues_StillHoldsAsOftenAsItSays(int period, int count)
    {
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 1);
        var held = 0;
        for (var trial = 0; trial < 60; trial++)
        {
            var values = noise.Sample(random, count + 1)
                .Select((error, i) => 2 * i + 5 * (i % period) + error).ToArray();
            var fit = period == 1
                ? ExponentialSmoothing.Fit(values[..count], trend: true)
                : ExponentialSmoothing.Fit(values[..count], period, trend: true);

            var interval = fit.PredictionIntervalAt(1, 0.95);
            if (values[count] >= interval.Lower && values[count] <= interval.Upper) held++;
        }

        Assert.InRange(held / 60.0, 0.95, 1);
    }

    [Fact]
    public void Fit_WhenTheLastStepsSayMoreThanTheAverageOne_ContinuesWithTheLastStep()
    {
        // with both weights at 1 the level is the last value, -73, and the trend the last step, -12. With a trend
        // weight of 0 the trend is the average step, -94 / 14, which is 2.4 times less likely
        double[] values = [21, 16, 9, 3, -1, -6, -14, -22, -32, -40, -44, -49, -52, -61, -73];

        var fit = ExponentialSmoothing.Fit(values, trend: true);

        Assert.Equal(-12, fit.Trend, 1e-9);
        Assert.Equal(-73 - 12, fit.Predict(1), 1e-9);
        Assert.Equal(-73 - 3 * 12, fit.Predict(3), 1e-9);
    }

    [Theory]
    [InlineData(1, 100)]
    [InlineData(2, 10)]
    [InlineData(4, 10)]
    public void Fit_WhenComparedWithEveryWeightOnAGrid_GivesTheForecastOfTheMostLikely(int period, int series)
    {
        var random = new Random(8);
        for (var trial = 0; trial < series; trial++)
        {
            // the level and the trend drift by up to a random size, and each value has an error as well
            var (height, step, drift, bend) = (0.0, random.Next(-5, 6), random.Next(4), random.Next(3));
            var values = Enumerable.Range(0, 2 * period + random.Next(8, 16)).Select(i =>
            {
                height += step + drift * (random.NextDouble() - 0.5);
                step += random.Next(-bend, bend + 1);
                return Math.Round(height + 5 * (i % period) + 4 * random.NextDouble());
            }).ToArray();
            var hasTrend = trial % 2 == 0;
            var fit = period == 1
                ? ExponentialSmoothing.Fit(values, hasTrend)
                : ExponentialSmoothing.Fit(values, period, hasTrend);

            var shares = Enumerable.Range(0, 21).Select(i => i / 20.0).ToArray();
            var expected = (
                from level in shares
                from trend in hasTrend ? shares : [0]
                from season in period == 1 ? [0] : shares
                select CostAndForecast(values, period, hasTrend, [level, trend, season]))
                .MinBy(found => found.Cost).Forecast;

            // the best weights lie between those of the grid, which moves the forecast a little
            var interval = fit.PredictionIntervalAt(1, 0.9);
            Assert.Equal(expected, fit.Predict(1), 0.03 * (interval.Upper - interval.Lower));
        }
    }

    [Fact]
    public void Predict_WhenEachQuarterGoesItsOwnWay_IsTheSameQuarterAYearBefore()
    {
        // two quarters go up by as much as the other two go down, so the level stays at 0. The steps get longer, so
        // only the last year counts: a level weight of 0, and a season weight of 1
        double[] years = [0, 2, 5, 9, 14, 20, 27, 35];
        double[] values = [.. years.SelectMany(height => new[] { height, -height, height, -height })];

        var fit = ExponentialSmoothing.Fit(values, period: 4);

        Assert.All([35.0, -35, 35, -35], (expected, i) => Assert.Equal(expected, fit.Predict(i + 1), 1e-6));
    }

    [Fact]
    public void Fit_WhenTwoValleysAreAlmostAsLow_GivesTheForecastOfTheLowest()
    {
        // the lowest is at a level weight of 0, so the forecast is the mean, 114 / 30. One at 0.156 is 0.2% less likely
        double[] digits = [4, 4, 4, 1, 1, 1, 7, 3, 1, 6, 5, 4, 7, 4, 4, 9, 7, 4, 3, 3, 2, 3, 6, 5, 1, 2, 0, 5, 3, 5];
        Assert.Equal(3.8, ExponentialSmoothing.Fit(digits).Predict(1), 1e-6);

        // from a search over every weight: the lowest is at level 0.4411 and season 1. One at 0.7572 and 0 gives -3.96
        double[] quarters = [1, 5, 7, 8, 4, 6, 4, 9, 1, 3, 2, 5, 1, 0, -3, 1];
        Assert.Equal(-2.72514, ExponentialSmoothing.Fit(quarters, period: 4).Predict(1), 1e-3);
    }

    // from mpmath with 60 digits, at the weights where the exact derivatives of the likelihood are 0: a level weight of
    // 0.6267, then 0.4411 with a season weight of 1, and 0.1176 with a trend weight of 1 and a season weight of 0
    [Theory]
    [InlineData(1, 0)]
    [InlineData(1e-6, 0)]
    [InlineData(1e6, 0)]
    [InlineData(1, 1e6)]
    public void Predict_WhenComparedWith60Digits_HasTenOfThem(double unit, double shift)
    {
        AssertPredicts(9.1204618648878275, [3, 5, 4, 8, 7, 9, 6, 9, 10, 9], period: 1, trend: false);
        AssertPredicts(
            -2.7251438710997155, [1, 5, 7, 8, 4, 6, 4, 9, 1, 3, 2, 5, 1, 0, -3, 1], period: 4, trend: false);
        AssertPredicts(
            20.676821770367770, [5, 9, 12, 6, 8, 13, 15, 10, 13, 16, 21, 14, 15, 21, 24, 20], period: 4, trend: true);

        void AssertPredicts(double expected, double[] values, int period, bool trend)
        {
            values = [.. values.Select(value => value * unit + shift)];
            var fit = period == 1
                ? ExponentialSmoothing.Fit(values, trend)
                : ExponentialSmoothing.Fit(values, period, trend);

            Assert.Equal(expected, (fit.Predict(1) - shift) / unit, 1e-9);
        }
    }

    // from mpmath with 60 digits, for the next value, the one after it and the last one of two seasons. At some of the
    // weights that the search starts from, a start grows 1e7 times larger or more on the way
    [Theory]
    [InlineData(420, 12, 1772.4456069809735, 1819.2463359371308, 1903.7704508100398)]
    [InlineData(600, 7, 2120.6766077069452, 2150.8766077069452, 2087.2294315051051)]
    [InlineData(1000, 12, 2734.0911577079649, 2792.9385013481477, 2816.4808917276946)]
    [InlineData(2000, 12, 4726.0491244250311, 4669.9316649419002, 4799.1873579482359)]
    public void Predict_WhenTheSeriesIsLong_HasTheDigitsOfAShortOne(
        int count, int period, double next, double second, double last)
    {
        // whole numbers: a line, a season, a level that drifts, and noise. The cubes look random
        var level = 0L;
        var values = Enumerable.Range(0, count).Select(i =>
        {
            var cube = (long)i * i * i;
            var month = i % period;
            level += (cube % 211 - 105) / 4;
            return (double)(1000 + 2 * i + 10 * (5 * month * month % 13) + level + cube % 101 - 50);
        }).ToArray();

        AssertPredicts(unit: 1, shift: 0);
        if (count > 600) return; // these take longer
        AssertPredicts(unit: 1e-6, shift: 0);
        AssertPredicts(unit: 1, shift: 1e9);

        void AssertPredicts(double unit, double shift)
        {
            var fit = ExponentialSmoothing.Fit([.. values.Select(v => v * unit + shift)], period, trend: true);

            // near 1e9 a double is rounded by 1e-7
            var room = shift == 0 ? 1e-6 : 1e-5;
            Assert.Equal(next, (fit.Predict(1) - shift) / unit, room);
            Assert.Equal(second, (fit.Predict(2) - shift) / unit, room);
            Assert.Equal(last, (fit.Predict(2 * period) - shift) / unit, room);
        }
    }

    [Fact]
    public void Fit_WhenALongSeriesNeedsWeightsThatLoseItsStart_SaysSo()
    {
        // made with a level weight of 0.15 and others of 0.95. The start is lost after about 420
        var random = new Random(4);
        var values = Months(480, () => Normal.Standard.Sample(random), level: 0.15, trend: 0.95, season: 0.95);

        var error = Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit(values, 12, trend: true));
        Assert.StartsWith("The 480 values are too many for the weights that suit them best", error.Message);

        // as the message says, the latest seasons can be fitted, or all of them without a trend
        ExponentialSmoothing.Fit(values[^120..], 12, trend: true);
        ExponentialSmoothing.Fit(values, 12);
    }

    [Fact]
    public void Fit_WhenASeriesHasNearlyLostItsStart_IsRightOrRefused()
    {
        // the last 300 of the same series. A start grows 2e4 times larger there, and rounding decides whether the
        // search ends well. So the last digit of a value, or another processor, can turn an answer into a refusal
        var random = new Random(4);
        var values = Months(480, () => Normal.Standard.Sample(random), level: 0.15, trend: 0.95, season: 0.95)[^300..];

        for (var copy = 0; copy < 8; copy++)
        {
            double[] moved = [.. values.Select(value => random.Next(2) == 0 ? value : Math.BitIncrement(value))];
            var next = double.NaN;
            var refusal = Record.Exception(() => next = ExponentialSmoothing.Fit(moved, 12, trend: true).Predict(1));

            // from mpmath with 60 digits. The 95% interval is 2 to each side
            if (refusal is null) Assert.Equal(-5.1736438, next, 1e-4);
            else Assert.StartsWith("The 300 values are too many", Assert.IsType<CalculationException>(refusal).Message);
        }
    }

    [Fact]
    public void Fit_WhenSuchWeightsAreMostLikelyOnlyBetweenThePointsOfTheGrid_SaysSo()
    {
        // twenty years with such weights, and then twenty others with errors of twice the size. Every point of the grid
        // that loses the start is less likely than the best of the rest, and a place between them is more likely
        var random = new Random(60);
        var early = Months(240, () => random.NextDouble() - 0.5, level: 0.1, trend: 0.9, season: 0.9);
        var late = Months(240, () => 2 * (random.NextDouble() - 0.5), level: 0.25, trend: 0.1, season: 0.95);
        double[] values = [.. early, .. late.Select(value => value + early[^1])];

        var error = Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit(values, 12, trend: true));

        Assert.StartsWith("The 480 values are too many for the weights that suit them best", error.Message);
    }

    /// <summary>A series that the model itself makes with these weights, from a start of 0.</summary>
    private static double[] Months(int count, Func<double> drawMiss, double level, double trend, double season)
    {
        var (height, rise, months) = (0.0, 0.0, new double[12]);
        return [.. Enumerable.Range(0, count).Select(i =>
        {
            var miss = drawMiss();
            var value = height + rise + months[i % 12] + miss;
            height += rise + level * miss;
            rise += level * trend * miss;
            months[i % 12] += (1 - level) * season * miss;
            return value;
        })];
    }

    [Fact]
    public void Predict_WhenTheTrendDriftsSlowly_FollowsItAndNotOneStraightLine()
    {
        // 1,000 values with a level weight of 0.3 and a trend weight of 0.01. With a trend weight of 0 the best line is
        // 8.3 worse in -2 * the log likelihood, and the forecast 90 steps ahead is 138.32
        var random = new Random(98);
        var (level, trend) = (100.0, 0.05);
        var values = Enumerable.Range(0, 1000).Select(_ =>
        {
            var miss = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            var value = level + trend + miss;
            level += trend + 0.3 * miss;
            trend += 0.3 * 0.01 * miss;
            return value;
        }).ToArray();

        var fit = ExponentialSmoothing.Fit(values, trend: true);

        // from mpmath with 60 digits, at weights of 0.31893 and 0.00916
        Assert.Equal(135.04249473, fit.Predict(1), 1e-6);
        Assert.Equal(135.69235407, fit.Predict(90), 1e-6);
    }

    [Fact]
    public void Fit_WhenTheSearchEndsBesideATrendWeightOfZero_GivesTheSameInOtherUnits()
    {
        // the most likely trend weight is 0.006, and 0 is less likely by only 0.001 in -2 * the log likelihood. A
        // rounding error, and so the units, once decided which of the two a search came to
        double[] values =
        [
            4, 2, -2, -4, 6, 7, -3, 18, 10, 17, 6, -5, 20, 16, 22, 1, 21, 31, 29, 33, 30, 13, 15, 20, 22, 19, 8, 8, 5,
            6, 16, 25, 30, 14, 34, 14, 27, 24, 16, 13, 24, 13, 16, 22, 30, 24, 31, 16, 24, 37, 34, 10, 36, 29, 27, 41,
            20, 19, 20, -1, 9, 10, 15, 7, 17, -4, -1, 15, 11, 10, 21, -2, 10, 20, 23, 8, 24, 12, 3, 13, 18, 23, 25, 8,
            23, 16, 10, -2, 14, 6, 14, 12, 12, -5, 8, -10, -7, 0, 0, -20, 3, -7, 7, 17, 6, -4
        ];

        var fit = ExponentialSmoothing.Fit(values, period: 12, trend: true);
        var other = ExponentialSmoothing.Fit([.. values.Select(value => value * 10_000)], period: 12, trend: true);

        Assert.Equal(fit.Predict(1), other.Predict(1) / 10_000, 1e-6);
        Assert.Equal(fit.Predict(24), other.Predict(24) / 10_000, 1e-6);
    }

    // at a level weight of 1 the season learns nothing, so the season weight has no slope there. For the first series a
    // level weight of 0.946 is more likely, by 1.0 in -2 * the log likelihood, and for the second 0.970, by 0.05. The
    // search only finds the first from a season weight of 1, and the second from 0
    [Theory]
    [InlineData(18, 240, 7, true, 0.232)]
    [InlineData(60, 120, 4, false, -0.214)]
    public void Fit_WhenTheSearchEndsAtALevelWeightOfOne_StillFindsASmallerOne(
        int seed, int count, int period, bool trend, double expected)
    {
        var random = new Random(seed);
        var values = new double[count];
        for (var i = 1; i < values.Length; i++) values[i] = 0.95 * values[i - 1] + random.NextDouble() - 0.5;

        var fit = ExponentialSmoothing.Fit(values, period, trend);

        Assert.Equal(expected, fit.Predict(1), 0.002);
    }

    [Fact]
    public void Fit_WhenALongSeriesHardlyBends_FindsTheMostLikelyWeights()
    {
        // a line with a wave of half the size of the errors. One value says little about so slow a bend, so the best
        // level weight can be about 1 / n. So the grid also goes up from 0.0002 in steps of 12%
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 1);
        double[] shares = [.. Enumerable.Range(0, 21).Select(i => i / 20.0)];
        double[] levels = [.. shares, .. Enumerable.Range(0, 60).Select(i => 0.0002 * Math.Pow(1.12, i))];
        for (var trial = 0; trial < 8; trial++)
        {
            double[] values =
                [.. noise.Sample(random, 150).Select((error, i) => 0.5 * i + 0.5 * Math.Sin(i * Math.PI / 75) + error)];
            var fit = ExponentialSmoothing.Fit(values, trend: true);

            var expected = (
                from level in levels
                from trend in shares
                select CostAndForecast(values, 1, true, [level, trend, 0])).MinBy(found => found.Cost).Forecast;

            var interval = fit.PredictionIntervalAt(1, 0.9);
            Assert.Equal(expected, fit.Predict(1), 0.03 * (interval.Upper - interval.Lower));
        }
    }

    [Theory]
    [InlineData(1, false, true)]
    [InlineData(1, true, true)]
    [InlineData(4, false, true)]
    [InlineData(4, true, true)]
    [InlineData(1, true, false)]
    [InlineData(4, true, false)]
    public void CostAndGradient_WhenTheWeightsVary_AgreesWithDifferences(int period, bool hasTrend, bool isRestricted)
    {
        var random = new Random(2);
        double[] values =
            [.. Enumerable.Range(0, 40).Select(i => 0.3 * i + 5 * (i % period) + 4 * random.NextDouble())];
        double[] ends = [0, 1.0 / 40, 1]; // a level weight of 1 / n is as low as that of a mean of all values

        for (var trial = 0; trial < 30; trial++)
        {
            double Weight() => trial < 15 ? ends[random.Next(3)] : random.NextDouble();
            double[] weights = [Weight(), hasTrend ? Weight() : 0, period > 1 ? Weight() : 0];

            var (cost, gradient) = ExponentialSmoothing.CostAndGradient(
                Vector<double>.From(values), period, hasTrend, Vector<double>.From(weights), isRestricted);

            Assert.Equal(CostAt(0, 0), cost, 1e-10);
            Assert.Equal(cost, ExponentialSmoothing.CostInParts(
                Vector<double>.From(values), period, hasTrend, Vector<double>.From(weights), isRestricted), 1e-10);
            Assert.All(gradient.ToArray(), (slope, i) =>
            {
                // the formulas go on smoothly beyond 0 and 1, so look to both sides
                const double h = 1e-5;
                var isUsed = i == 0 || (i == 1 && hasTrend) || (i == 2 && period > 1);
                var expected = isUsed ? (CostAt(i, h) - CostAt(i, -h)) / (2 * h) : 0;
                Assert.Equal(expected, slope, 1e-5 * (1 + Math.Abs(slope)));
            });

            double CostAt(int i, double step)
            {
                double[] moved = [.. weights];
                moved[i] += step;
                return CostAndForecast(values, period, hasTrend, moved, isRestricted).Cost / values.Length;
            }
        }
    }

    /// <summary>
    /// -2 * the log likelihood of these weights, apart from a constant, and the forecast of the next value. The
    /// restricted likelihood is the one that the forecasts are chosen by, and the plain one belongs to Aicc.
    /// </summary>
    private static (double Cost, double Forecast) CostAndForecast(
        double[] values, int period, bool hasTrend, double[] weights, bool isRestricted = true)
    {
        // the misses are linear in the start. Take each column of U, the misses from a start of 1 in one unknown, out
        // of the later columns and of the misses (Gram-Schmidt). The squares left multiply to det(U^T * U)
        // the value to forecast is one more row, as a 0, and is not fitted. Its miss is then minus the forecast
        var n = values.Length;
        var unknowns = hasTrend ? period + 1 : period;
        double[][] columns =
        [
            .. Enumerable.Range(0, unknowns).Select(j => Misses(new double[n + 1], j)), Misses([.. values, 0], -1)
        ];
        var logDeterminant = 0.0;
        for (var j = 0; j < unknowns; j++)
        {
            var size = Dot(columns[j], columns[j]);
            logDeterminant += Math.Log(size);
            for (var k = j + 1; k <= unknowns; k++)
            {
                var share = Dot(columns[j], columns[k]) / size;
                for (var i = 0; i <= n; i++) columns[k][i] -= share * columns[j][i];
            }
        }

        var logSquares = Math.Log(Dot(columns[^1], columns[^1]));

        return (isRestricted ? (n - unknowns) * logSquares + logDeterminant : n * logSquares, -columns[^1][n]);

        double Dot(double[] a, double[] b) => TensorPrimitives.Dot<double>(a.AsSpan(0, n), b.AsSpan(0, n));

        // the weighted averages of a textbook. The unknowns are the level, the later months, and the trend
        double[] Misses(double[] series, int unknown)
        {
            var level = unknown == 0 ? 1.0 : 0;
            var trend = unknown == period ? 1.0 : 0;
            var season = Enumerable.Range(0, period).Select(month => month > 0 && month == unknown ? 1.0 : 0).ToArray();
            var misses = new double[series.Length];
            for (var i = 0; i < misses.Length; i++)
            {
                var month = i % period;
                misses[i] = series[i] - (level + trend + season[month]);
                var before = level;
                level = weights[0] * (series[i] - season[month]) + (1 - weights[0]) * (level + trend);
                trend = weights[1] * (level - before) + (1 - weights[1]) * trend;
                season[month] = weights[2] * (series[i] - level) + (1 - weights[2]) * season[month];
            }

            return misses;
        }
    }

    [Fact]
    public void PredictionIntervalAt_WhenThereAreOnlyThreeYears_HoldsAsOftenAsItSays()
    {
        // the usual formula, which takes the start as known, held about 83% for this model
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 1);
        var held = 0;
        for (var trial = 0; trial < 60; trial++)
        {
            var values = Drifting(noise.Sample(random, 48));
            var fit = ExponentialSmoothing.Fit(values[..36], period: 12);

            held += Enumerable.Range(1, 12).Count(step =>
            {
                var interval = fit.PredictionIntervalAt(step, 0.95);
                return values[35 + step] >= interval.Lower && values[35 + step] <= interval.Upper;
            });
        }

        Assert.InRange(held / 720.0, 0.90, 0.98);

        // the model itself: 0.3 of each error stays in the level, and 0.2 * 0.7 of it in the season
        static double[] Drifting(double[] errors)
        {
            var level = 100.0;
            var season = Enumerable.Range(0, 12).Select(month => 10 * Math.Sin(month * Math.PI / 6)).ToArray();
            return [.. errors.Select((error, i) =>
            {
                var value = level + season[i % 12] + error;
                level += 0.3 * error;
                season[i % 12] += 0.14 * error;
                return value;
            })];
        }
    }

    [Theory]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    [InlineData(-1, 0)]
    [InlineData(1, 1e6)]
    [InlineData(1, -1e10)]
    public void Fit_WhenTheUnitsChange_GivesTheSameForecast(double scale, double shift)
    {
        var plain = ExponentialSmoothing.Fit(Visitors, period: 4, trend: true);
        var other = ExponentialSmoothing.Fit(
            [.. Visitors.Select(value => value * scale + shift)], period: 4, trend: true);

        var expected = plain.PredictionIntervalAt(5, 0.9);
        var actual = other.PredictionIntervalAt(5, 0.9);

        Assert.Equal(plain.Predict(5), (other.Predict(5) - shift) / scale, 1e-3);
        Assert.Equal(expected.Upper - expected.Lower, (actual.Upper - actual.Lower) / Math.Abs(scale), 1e-3);
    }

    [Theory]
    [InlineData(1, 1e10)]
    [InlineData(1, -1e13)]
    [InlineData(4, 1e10)]
    [InlineData(4, -1e13)]
    public void Fit_WhenALargeConstantIsAdded_AddsItToTheForecastOnly(int period, double constant)
    {
        // whole numbers, so that the sums are exact. Half of the series rise, and all have a season of the period
        var random = new Random(1);
        for (var trial = 0; trial < 8; trial++)
        {
            double[] values =
                [.. Enumerable.Range(0, 20).Select(i => trial % 2 * 3 * i + 5 * (i % period) + random.Next(12))];

            var plain = Fit(values, trend: trial % 2 == 1);
            var moved = Fit([.. values.Select(value => value + constant)], trend: trial % 2 == 1);

            Assert.Equal(plain.Trend, moved.Trend);
            Assert.Equal(plain.Residuals.ToArray(), moved.Residuals.ToArray());
            Assert.All([1, 2, 7], step => Assert.Equal(plain.Predict(step), moved.Predict(step) - constant, 0.01));

            var expected = plain.PredictionIntervalForSum(3, 0.9);
            var actual = moved.PredictionIntervalForSum(3, 0.9);
            Assert.Equal(expected.Lower, actual.Lower - 3 * constant, 0.02);
            Assert.Equal(expected.Upper, actual.Upper - 3 * constant, 0.02);
        }

        ExponentialSmoothing Fit(double[] values, bool trend) =>
            period == 1 ? ExponentialSmoothing.Fit(values, trend) : ExponentialSmoothing.Fit(values, period, trend);
    }

    [Theory]
    [InlineData(0, 100, 3e-10, 3e-11)] // the sums round, by a share of the range
    [InlineData(1e10, 0, 3e-5, 3e-6)] // neighbours of 1e10 are 2e-6 apart, so the values are rounded already
    [InlineData(-1e10, 0, 3e-5, 3e-6)]
    [InlineData(1e10, 100, 3e-5, 3e-6)]
    public void Fit_WhenTheScatterIsOnlyRounding_Refuses(double first, double rise, double real, double rounding)
    {
        // a line with a scatter to both sides in turn, or a level if there is no rise
        double[] Values(double scatter) =>
            [.. Enumerable.Range(0, 11).Select(i => first + rise * i / 10 + (i % 2 == 0 ? scatter : -scatter))];

        var fit = ExponentialSmoothing.Fit(Values(real), trend: rise != 0);

        Assert.Equal(rise / 10, fit.Trend, 1e-4);
        Assert.Equal(real, Math.Sqrt(fit.Residuals.SquaredNorm / 11), 0.2 * real);
        Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit(Values(rounding), trend: rise != 0));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void Fit_WhenALineIsAlmostExact_StillLearnsFromTheMisses(int period)
    {
        // the forecast is linear in the values, so a scatter a million times smaller gives misses a million times
        // smaller. The line rises by 1000, and the scatter is about 0.1 and 1e-7
        double[] Misses(double scatter)
        {
            var random = new Random(3);
            double[] values =
                [.. Enumerable.Range(0, 30).Select(i => 34 * i + 40 * (i % period) + scatter * random.Next(9))];
            var fit = period == 1
                ? ExponentialSmoothing.Fit(values, trend: true)
                : ExponentialSmoothing.Fit(values, period, trend: true);
            return [.. fit.Residuals.ToArray().Select(miss => miss / scatter)];
        }

        Assert.All(Misses(1e-2).Zip(Misses(1e-8)), pair => Assert.Equal(pair.First, pair.Second, 0.001));
    }

    [Theory]
    [InlineData(1e-200)] // the squares of the misses are 0
    [InlineData(1e-162)] // here they have lost most of their digits
    [InlineData(1e200)] // and here they are infinite
    public void Fit_WhenTheSearchCannotConverge_Throws(double scale)
    {
        double[] values = [21, 16, 19, 13, 11, 16, 14, 12, 18, 10, 14, 9, 12, 11, 13];

        var error = Assert.Throws<CalculationException>(
            () => ExponentialSmoothing.Fit([.. values.Select(value => value * scale)]));

        Assert.StartsWith("The search for the weights did not converge", error.Message);
        Assert.EndsWith("use other units", error.Message);
    }

    [Fact]
    public void PredictionIntervalAt_WhenTheCallerChangesTheVectors_StaysTheSame()
    {
        var values = Visitors.ToArray();
        var fit = ExponentialSmoothing.Fit(values, period: 4);
        var before = fit.PredictionIntervalAt(3, 0.95);

        values[0] = 1000;
        fit.Residuals[0] = 1000;

        Assert.Equal(before, fit.PredictionIntervalAt(3, 0.95));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0.1, 0)]
    [InlineData(0.1, 0.3)]
    public void Fit_WhenThereAreNoErrors_Refuses(double level, double slope)
    {
        var values = Enumerable.Range(0, 36).Select(i => level + slope * i + slope * (i % 12)).ToArray();

        var error = Assert.Throws<CalculationException>(
            () => ExponentialSmoothing.Fit(values, period: 12, trend: true));

        Assert.Contains("no errors to learn from", error.Message);
        Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit([0, 0, 0, 0, 0]));
        Assert.Throws<CalculationException>(() => ExponentialSmoothing.Fit([1e10, 1e10, 1e10, 1e10, 1e10]));
    }

    [Fact]
    public void Fit_WhenAMonthIsMissing_SaysWhichAndWhatToDo()
    {
        var values = Enumerable.Range(0, 36).Select(i => i == 17 ? double.NaN : i % 7).ToArray();

        var error = Assert.Throws<ArgumentException>("values", () => ExponentialSmoothing.Fit(values, period: 12));

        Assert.StartsWith("values[17] is NaN, but must be finite. Put an estimate in its place", error.Message);
        Assert.Contains("the mean of the values 12 before and after it", error.Message);
    }

    [Fact]
    public void Members_WhenArgumentsAreNotUsable_NameThem()
    {
        Assert.Throws<ArgumentOutOfRangeException>("period", () => ExponentialSmoothing.Fit(Visitors, period: 1));
        var days = Assert.Throws<ArgumentOutOfRangeException>(
            "period", () => ExponentialSmoothing.Fit(new double[800], period: 365));
        Assert.Contains("use 7 for the week", days.Message);
        Assert.Contains("At least 5 values", Assert.Throws<ArgumentException>(
            "values", () => ExponentialSmoothing.Fit([1, 2, 4, 3])).Message);
        Assert.Contains("At least 24 values", Assert.Throws<ArgumentException>(
            "values", () => ExponentialSmoothing.Fit(Visitors.AsSpan(0, 23), period: 12)).Message);

        var fit = ExponentialSmoothing.Fit(Visitors, period: 4);
        Assert.Throws<ArgumentOutOfRangeException>("step", () => fit.Predict(0));
        Assert.Throws<ArgumentOutOfRangeException>("step", () => fit.PredictionIntervalAt(0, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("steps", () => fit.PredictionIntervalForSum(0, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => fit.PredictionIntervalAt(1, 95));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(12)]
    public void Fit_WhenThereAreOnlyTwoPeriods_StillGivesARange(int period)
    {
        var random = new Random(period);
        var values = Enumerable.Range(0, Math.Max(2 * period, 5))
            .Select(i => i % period + random.NextDouble()).ToArray();

        var interval = ExponentialSmoothing.Fit(values, period).PredictionIntervalAt(1, 0.95);

        Assert.InRange(interval.Upper - interval.Lower, 0.1, 1000);
    }

    private static void AssertInterval(double center, double half, PredictionInterval actual)
    {
        Assert.Equal(center - half, actual.Lower, 1e-6);
        Assert.Equal(center + half, actual.Upper, 1e-6);
    }
}
