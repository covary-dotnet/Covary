using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class SampleStatisticsTests
{
    [Fact]
    public void MeanAndMedian_WhenOneValueIsWild_OnlyTheMeanMoves()
    {
        double[] values = [1, 2, 3, 4, 5];
        double[] withWildValue = [1, 2, 3, 4, 500];

        Assert.Equal(3, values.Mean());
        Assert.Equal(3, values.Median());

        // (1 + 2 + 3 + 4 + 500) / 5 = 102
        Assert.Equal(102, withWildValue.Mean());
        Assert.Equal(3, withWildValue.Median());
    }

    [Fact]
    public void Median_WhenCountIsEven_ReturnsHalfwayBetweenTheMiddleTwo()
    {
        double[] values = [4, 1, 3, 2];

        Assert.Equal(2.5, values.Median());
    }

    [Fact]
    public void Median_WhenValuesAreUnsorted_LeavesThemInOrder()
    {
        double[] values = [5, 1, 3];

        Assert.Equal(3, values.Median());
        Assert.Equal([5, 1, 3], values);
    }

    [Theory]
    [InlineData(0, 10)]
    [InlineData(0.25, 17.5)] // 0.25 * 3 gaps = 0.75 of the way from 10 to 20
    [InlineData(0.5, 25)]
    [InlineData(1, 40)]
    public void Quantile_WhenGivenWorkedExample_ReturnsExpectedValue(double probability, double expected)
    {
        double[] values = [40, 10, 30, 20];

        Assert.Equal(expected, values.Quantile(probability));
    }

    [Fact]
    public void Quantile_WhenComparedWithPython_Agrees()
    {
        double[] values = [3, 1, 4, 1, 5, 9, 2, 6];

        // from Python: statistics.quantiles(values, n=10, method='inclusive')
        double[] expected = [1.0, 1.4, 2.1, 2.8, 3.5, 4.2, 4.9, 5.6, 6.9];

        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], values.Quantile((i + 1) / 10.0), precision: 12);
        }
    }

    [Fact]
    public void Variance_WhenGivenWorkedExample_DividesByNOrOneLess()
    {
        // mean = (1 + 3 + 8) / 3 = 4, and the squared distances are 9 + 1 + 16 = 26
        double[] values = [1, 3, 8];

        Assert.Equal(26.0 / 3, values.PopulationVariance(), precision: 12);
        Assert.Equal(13, values.SampleVariance(), precision: 12);
        Assert.Equal(Math.Sqrt(26.0 / 3), values.PopulationStandardDeviation(), precision: 12);
        Assert.Equal(Math.Sqrt(13), values.SampleStandardDeviation(), precision: 12);
    }

    [Fact]
    public void VarianceAndCovariance_WhenTheMeanHasToRound_StayExact()
    {
        // the mean is 1e16 + 1, but doubles are 2 apart there. The distances from it are -1 and 1, so the squares add
        // up to 2. From 1e16 they are 0 and 2, and the squares would add up to 4
        double[] values = [1e16, 1e16 + 2];
        double[] falling = [1e16 + 2, 1e16];

        Assert.Equal(1, values.PopulationVariance());
        Assert.Equal(2, values.SampleVariance());
        Assert.Equal(2, values.SampleCovariance(values));
        Assert.Equal(-2, values.SampleCovariance(falling));
    }

    [Fact]
    public void SampleVariance_WhenAveragedOverEverySample_ReturnsThePopulationVariance()
    {
        // mean 3, so the variance is (9 + 0 + 9) / 3 = 6
        double[] population = [0, 3, 6];
        Assert.Equal(6, population.PopulationVariance());

        // all 9 ways to draw two values, where the same one can come up twice
        var samples = population.SelectMany(a => population.Select(b => new[] { a, b })).ToArray();

        // on average, dividing by n = 2 gives only (n - 1) / n = half of the variance, and dividing by n - 1 all of it
        Assert.Equal(3, samples.Average(sample => sample.PopulationVariance()), precision: 12);
        Assert.Equal(6, samples.Average(sample => sample.SampleVariance()), precision: 12);
    }

    [Fact]
    public void SampleCovariance_WhenGivenWorkedExample_TakesItsSignFromTheDirection()
    {
        double[] x = [1, 3, 8];
        double[] rising = [2, 2, 5];
        double[] falling = [-2, -2, -5];

        // the means of x and rising are 4 and 3, so the products total (-3 * -1) + (-1 * -1) + (4 * 2) = 12
        // and the covariance is 12 / 2 = 6
        Assert.Equal(6, x.SampleCovariance(rising), precision: 12);
        Assert.Equal(-6, x.SampleCovariance(falling), precision: 12);
    }

    [Fact]
    public void Correlation_WhenGivenWorkedExample_IgnoresUnits()
    {
        // the covariance is 2 and both variances are 2.5, so the correlation is 2 / 2.5 = 0.8
        double[] meters = [1, 2, 3, 4, 5];
        double[] centimeters = [100, 200, 300, 400, 500];
        double[] y = [2, 1, 4, 3, 5];

        Assert.Equal(0.8, meters.Correlation(y), precision: 12);
        Assert.Equal(200, centimeters.SampleCovariance(y), precision: 10);
        Assert.Equal(0.8, centimeters.Correlation(y), precision: 12);
    }

    [Fact]
    public void Statistics_WhenValuesAreWholeNumbers_AreWorkedOutInDoubles()
    {
        // mean = 10 / 4 = 2.5, and the squared distances are 2.25 + 0.25 + 0.25 + 2.25 = 5
        int[] rolls = [4, 1, 3, 2];
        double[] payouts = [8, 2, 6, 4];

        Assert.Equal(2.5, rolls.Mean());
        Assert.Equal(2.5, rolls.Median());
        Assert.Equal(1.75, rolls.Quantile(0.25)); // 0.25 * 3 gaps = 0.75 of the way from 1 to 2
        Assert.Equal(1.25, rolls.PopulationVariance());
        Assert.Equal(5.0 / 3, rolls.SampleVariance(), precision: 14);

        // each payout is twice the roll, so the covariance is twice the variance
        Assert.Equal(10.0 / 3, rolls.SampleCovariance(payouts), precision: 14);
        Assert.Equal(1, rolls.Correlation(payouts), precision: 14);

        // the distance between these does not fit in an int
        int[] large = [int.MinValue, int.MaxValue];
        Assert.Equal(-0.5, large.Mean());
    }

    [Fact]
    public void Statistics_WhenWholeNumbersHaveMoreDigitsThanADouble_LoseNone()
    {
        // DateTime.Ticks of five moments. The mean is 400 above the start, and the squares of -300, -200, -100, 100 and
        // 500 add up to 400,000. Doubles are 128 apart there
        const long Start = 639000000000000000;
        long[] ticks = [Start + 100, Start + 200, Start + 300, Start + 500, Start + 900];

        Assert.Equal(100_000, ticks.SampleVariance());
        Assert.Equal(80_000, ticks.PopulationVariance());
        Assert.Equal(100_000, ticks.SampleCovariance(ticks));
        Assert.Equal(1000, ticks.SampleCovariance<long, double>([1, 2, 3, 5, 9]));
        Assert.Equal(1000, new double[] { 1, 2, 3, 5, 9 }.SampleCovariance<double, long>(ticks));

        AssertStepsOfOne(long.MaxValue - 9, long.MinValue, i => i);
        AssertStepsOfOne(ulong.MaxValue - 9, ulong.MinValue, i => (ulong)i);
        AssertStepsOfOne(Int128.MaxValue - 9, Int128.MinValue, i => i);
        AssertStepsOfOne(UInt128.MaxValue - 9, UInt128.MinValue, i => (UInt128)i);
        AssertStepsOfOne(BigInteger.Pow(10, 60), -BigInteger.Pow(10, 60), i => i);
        AssertStepsOfOne(1e27m, -1e27m, i => i);

        static void AssertStepsOfOne<T>(T high, T low, Func<int, T> from) where T : INumber<T>
        {
            foreach (var start in new[] { high, T.Zero, low })
            {
                // the mean is 4 above the start, and the squares of -3, -2, -1, 1 and 5 add up to 40
                T[] values = [.. new[] { 9, 1, 2, 3, 5 }.Select(i => start + from(i))];
                T[] falling = [.. new[] { 1, 9, 8, 7, 5 }.Select(i => start + from(i))];

                Assert.Equal(double.CreateChecked(start + from(4)), values.Mean());
                Assert.Equal(10, values.SampleVariance(), precision: 12);
                Assert.Equal(-10, values.SampleCovariance(falling), precision: 12);
                Assert.Equal(-1, values.Correlation(falling), precision: 12);
            }
        }
    }

    [Fact]
    public void Statistics_WhenWholeNumbersSpanTheWholeRange_DoNotOverflow()
    {
        // two values a distance d apart have a mean halfway and a variance of d^2 / 2, here with d = 2^64 or 2^128
        long[] longs = [long.MinValue, long.MaxValue];
        ulong[] ulongs = [ulong.MaxValue, 0];
        Int128[] int128s = [Int128.MaxValue, Int128.MinValue];

        Assert.Equal(0, longs.Mean());
        Assert.Equal(Math.Pow(2, 63), ulongs.Mean());
        Assert.Equal(Math.Pow(2, 127), longs.SampleVariance());
        Assert.Equal(Math.Pow(2, 127), ulongs.SampleVariance());
        Assert.Equal(-Math.Pow(2, 127), longs.SampleCovariance(ulongs));
        Assert.Equal(Math.Pow(2, 255), int128s.SampleVariance());
    }

    [Fact]
    public void Statistics_WhenValuesAreDecimals_UseAllTheirDigits()
    {
        // 0.01 0.02 0.03 0.05 0.09 above the start, where doubles are 16,384 apart
        decimal[] amounts = [1e20m + 0.01m, 1e20m + 0.02m, 1e20m + 0.03m, 1e20m + 0.05m, 1e20m + 0.09m];

        Assert.Equal(0.001, amounts.SampleVariance(), precision: 15);
        Assert.Equal(0.1, amounts.SampleCovariance<decimal, int>([1, 2, 3, 5, 9]), precision: 13);
        Assert.Equal(1, amounts.Correlation<decimal, int>([1, 2, 3, 5, 9]), precision: 13);
    }

    [Theory]
    [InlineData("1e-6")]
    [InlineData("1")]
    [InlineData("1e6")]
    public void Correlation_WhenDecimalsVaryByTheirLastDigits_ThrowsOnlyForRounding(string text)
    {
        // a decimal keeps 28 digits, and at most 28 after the point. 1m / 3 * 3 is 0.9999999999999999999999999999
        var size = decimal.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
        var step = 1e-28m * Math.Max(1, size);
        double[] y = [1, 2, 3];

        Assert.Throws<CalculationException>(() => new[] { size / 3 * 3, size, size }.Correlation(y));
        Assert.Throws<CalculationException>(() => new[] { size - 9 * step, size, size + 9 * step }.Correlation(y));
        Assert.Equal(1, new[] { size - 11 * step, size, size + 11 * step }.Correlation(y), precision: 14);
    }

    [Fact]
    public void Correlation_WhenWholeNumbersAreAllEqual_Throws()
    {
        long[] same = [639000000000000001, 639000000000000001, 639000000000000001];
        long[] almost = [639000000000000001, 639000000000000001, 639000000000000002];

        Assert.Throws<CalculationException>(() => same.Correlation(almost));
        Assert.Throws<CalculationException>(() => almost.Correlation(same));
        Assert.Equal(1, almost.Correlation(almost), precision: 14);
    }

    [Fact]
    public void Correlation_WhenPointsLieOnACurve_CanBeZero()
    {
        // y = x^2, so x decides y exactly, but the falling half cancels the rising half
        double[] x = [-2, -1, 0, 1, 2];
        double[] y = [4, 1, 0, 1, 4];

        Assert.Equal(0, x.Correlation(y), precision: 12);
    }

    [Fact]
    public void Correlation_WhenPointsLieOnALine_IsNeverBeyondOne()
    {
        double[] x = [1, 2, 4];
        double[] rising = [3, 6, 12];
        double[] falling = [-3, -6, -12];

        // without the clamp, rounding makes these 1.0000000000000002 and its negative
        Assert.Equal(1, x.Correlation(rising));
        Assert.Equal(-1, x.Correlation(falling));
    }

    [Fact]
    public void Statistics_WhenValuesAreTimestamps_KeepsItsAccuracy()
    {
        // expected values worked out with exact fractions in Python
        double[] time = [1.7e9, 1.7e9 + 0.5, 1.7e9 + 1.25, 1.7e9 + 3, 1.7e9 + 4.75];
        double[] temperature = [20.1, 20.4, 20.2, 21.0, 21.9];

        Assert.Equal(1700000001.9, time.Mean());
        Assert.Equal(3.83125, time.SampleVariance(), precision: 10);
        Assert.Equal(1.40875, time.SampleCovariance(temperature), precision: 10);
        Assert.Equal(0.964353110298398, time.Correlation(temperature), precision: 10);
    }

    [Fact]
    public void Mean_WhenManyTimestampsAreAdded_DoesNotDrift()
    {
        // equal values must average to themselves. A plain total rounds at every step, and ends up 0.02 seconds out
        var time = Enumerable.Repeat(1.7e9 + 0.1, 1_000_000).ToArray();

        Assert.Equal(1.7e9 + 0.1, time.Mean());
    }

    [Fact]
    public void VarianceAndCovariance_WhenAMillionValuesAreAdded_LoseNoDigits()
    {
        // whole numbers from 1e8 on, so that the exact sums fit in 128 bits
        // variance = (n * sum(x^2) - sum(x)^2) / (n * (n - 1))
        const int Count = 1_000_000;
        var random = new Random(1);
        var values = new double[Count];
        Int128 sum = 0, sumOfSquares = 0;
        for (var i = 0; i < Count; i++)
        {
            var value = random.Next(100_000_000, 101_000_000);
            values[i] = value;
            sum += value;
            sumOfSquares += (Int128)value * value;
        }

        var exact = (double)(Count * sumOfSquares - sum * sum) / ((double)Count * (Count - 1));

        // one addition after another, the error was 4e-14 of the answer
        Assert.Equal(1, values.SampleVariance() / exact, 5e-15);
        Assert.Equal((double)sum / Count, values.Mean(), 1e-15 * 1e8);

        // the covariance adds up in the same way, and that with 3 * x + 1 is 3 times the variance
        var line = values.Select(value => 3 * value + 1).ToArray();
        Assert.Equal(3, values.SampleCovariance<double, double>(line) / exact, 1.5e-14);
        Assert.Equal(1, values.Correlation<double, double>(line), 5e-15);
    }

    [Fact]
    public void Mean_WhenOneValueIsFarFromTheRest_DoesNotDependOnTheOrder()
    {
        // one bad reading at the start of a file, then a million of 0.1
        double[] badFirst = [1e6, .. Enumerable.Repeat(0.1, 1_000_000)];
        double[] badLast = [.. badFirst.Reverse()];

        // (1e6 + 1e6 * 0.1) / 1,000,001. Adding up the distances from 1e6 only once is 1.5e-5 of this out
        var expected = 1_100_000 / 1_000_001.0;

        Assert.Equal(expected, badFirst.Mean(), tolerance: 1e-10 * expected);
        Assert.Equal(expected, badLast.Mean(), tolerance: 1e-10 * expected);
    }

    [Fact]
    public void Mean_WhenValuesAreSkewed_MatchesTheKnownSum()
    {
        // 1/1^3 + 1/2^3 + 1/3^3 + ..., where the first value alone is most of the total
        // mpmath gives the sum of the first 100,000 terms to 50 digits
        double[] values = [.. Enumerable.Range(1, 100_000).Select(i => Math.Pow(i, -3))];
        const double Sum = 1.2020569031095948;

        // adding up the distances from the first value only once is 3e-9 of the mean out
        Assert.Equal(Sum / 100_000, values.Mean(), tolerance: 1e-13 * Sum / 100_000);
    }

    [Fact]
    public void Mean_WhenTheTotalWouldOverflow_StillFindsIt()
    {
        // the largest double is about 1.8e308, and these add up to 5.0e308
        double[] values = [1.7e308, 1.6e308, 1.7e308];

        Assert.Equal(5.0 / 3 * 1e308, values.Mean(), tolerance: 1e293);
    }

    [Fact]
    public void Statistics_WhenValuesAreAllEqual_HaveThatMeanAndNoSpread()
    {
        // adding these up and dividing by 3 gives 0.6999999999999998
        double[] values = [0.7, 0.7, 0.7];

        Assert.Equal(0.7, values.Mean());
        Assert.Equal(0, values.PopulationVariance());
    }

    [Fact]
    public void Statistics_WhenGivenOneValue_HasACenterButNoSampleSpread()
    {
        double[] values = [7];

        Assert.Equal(7, values.Mean());
        Assert.Equal(7, values.Median());
        Assert.Equal(0, values.PopulationVariance());
        Assert.Equal(0, values.PopulationStandardDeviation());

        Assert.Throws<ArgumentException>("values", () => values.SampleVariance());
        Assert.Throws<ArgumentException>("values", () => values.SampleStandardDeviation());
        Assert.Throws<ArgumentException>("x", () => values.SampleCovariance(values));
    }

    [Fact]
    public void Correlation_OfNFloat_ThrowsForRoundingAsForADouble()
    {
        NFloat[] rises = [1, 2, 3];
        NFloat[] onlyRounding = [(NFloat)0.1 + (NFloat)0.2, (NFloat)0.3, (NFloat)0.3];

        Assert.Throws<CalculationException>(() => onlyRounding.Correlation(rises));
    }

    [Fact]
    public void Correlation_WhenASeriesDoesNotVary_ThrowsNamingIt()
    {
        double[] varying = [1, 2, 3];
        double[] constant = [2, 2, 2];
        double[] onlyRounding = [0.1 + 0.2, 0.3, 0.3]; // 0.1 + 0.2 is 0.30000000000000004

        var errorX = Assert.Throws<CalculationException>(() => constant.Correlation(varying));
        var errorY = Assert.Throws<CalculationException>(() => varying.Correlation(onlyRounding));

        Assert.Contains("x does not vary", errorX.Message);
        Assert.Contains("y does not vary", errorY.Message);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_Throws(double probability)
    {
        double[] values = [1, 2];

        var exception = Assert.Throws<ArgumentOutOfRangeException>("probability", () => values.Quantile(probability));

        Assert.Equal(probability, exception.ActualValue);
        Assert.Contains("from 0 to 1", exception.Message);
    }

    [Fact]
    public void Statistics_WhenEmpty_Throws()
    {
        double[] values = [];

        Assert.Throws<ArgumentException>("values", () => values.Mean());
        Assert.Throws<ArgumentException>("values", () => values.Median());
        Assert.Throws<ArgumentException>("values", () => values.PopulationVariance());
        Assert.Throws<ArgumentException>("values", () => values.PopulationStandardDeviation());
        Assert.Throws<ArgumentException>("values", () => values.SampleVariance());
        Assert.Throws<ArgumentException>("x", () => values.SampleCovariance(values));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Statistics_WhenValueIsNotFinite_ThrowsNamingItsPosition(double bad)
    {
        double[] values = [1, 2, bad];
        double[] x = [1, 2, 3];
        double[] y = [1, bad, 3];

        var mean = Assert.Throws<ArgumentException>("values", () => values.Mean());
        var median = Assert.Throws<ArgumentException>("values", () => values.Median());
        var covariance = Assert.Throws<ArgumentException>("y", () => x.SampleCovariance(y));

        Assert.Contains("values[2]", mean.Message);
        Assert.Contains("values[2]", median.Message);
        Assert.Contains("y[1]", covariance.Message);
    }

    [Fact]
    public void SampleCovariance_WhenLengthsDiffer_Throws()
    {
        double[] two = [1, 2];
        double[] three = [1, 2, 3];

        Assert.Throws<ArgumentException>("y", () => three.SampleCovariance(two));
        Assert.Throws<ArgumentException>("y", () => two.SampleCovariance(three));
    }

    [Fact]
    public void Statistics_WhenValuesAreTooFarApart_ThrowsInsteadOfReturningInfinity()
    {
        // the distance between these is 3e308, and the largest double is about 1.8e308
        double[] tooFarToSubtract = [-1.5e308, 1.5e308];

        AssertTooLarge("values", () => tooFarToSubtract.Mean());
        AssertTooLarge("values", () => tooFarToSubtract.Median());

        // these can be averaged, but their squares cannot be held
        double[] tooFarToSquare = [-1e200, 1e200];

        AssertTooLarge("values", () => tooFarToSquare.SampleVariance());
        AssertTooLarge("x and y", () => tooFarToSquare.SampleCovariance(tooFarToSquare));
    }

    [Fact]
    public void CovarianceAndCorrelation_WhenOneSeriesIsTooFarApart_ThrowNamingIt()
    {
        double[] near = [1, 2];
        double[] tooFarToSubtract = [-1.5e308, 1.5e308];
        double[] tooFarToSquare = [-1e200, 1e200];

        AssertTooLarge("x", () => tooFarToSubtract.SampleCovariance(near));
        AssertTooLarge("y", () => near.SampleCovariance(tooFarToSubtract));

        // the covariance of these is only about 1e200, but the correlation needs the square of each distance
        AssertTooLarge("x", () => tooFarToSquare.Correlation(near));
        AssertTooLarge("y", () => near.Correlation(tooFarToSquare));
    }

    [Fact]
    public void SpearmanCorrelation_WhenYAlwaysRises_IsOneOnACurveToo()
    {
        double[] x = [1, 2, 3, 4, 5];
        double[] cubes = [1, 8, 27, 64, 125];
        double[] lastIsWild = [1, 2, 3, 4, 5000];

        Assert.Equal(1, x.SpearmanCorrelation(cubes), precision: 14);
        Assert.Equal(1, x.SpearmanCorrelation(lastIsWild), precision: 14);
        Assert.Equal(-1, x.SpearmanCorrelation([5, 4, 3, 2, 1]), precision: 14);

        // Pearson's coefficient measures how straight the line is, and is 0.94 and 0.71
        Assert.True(x.Correlation(cubes) < 0.95);
        Assert.True(x.Correlation(lastIsWild) < 0.75);
    }

    [Fact]
    public void SpearmanCorrelation_WhenThereAreNoTies_MatchesTheTextbookFormula()
    {
        // the ranks differ by -1, 1, -1, 1 and 0, so 1 - 6 * 4 / (5 * (5^2 - 1)) = 0.8
        double[] x = [10, 20, 30, 40, 50];
        double[] y = [0.2, 0.1, 0.4, 0.3, 0.5];

        Assert.Equal(0.8, x.SpearmanCorrelation(y), precision: 14);
    }

    [Fact]
    public void SpearmanCorrelation_WhenThereAreTies_SharesTheirRanks()
    {
        // the ranks are 1, 2.5, 2.5, 4 and 1, 3, 2, 4, and both have a mean of 2.5
        // the products of the distances total 4.5, and the squares 4.5 and 5, which gives 4.5 / root(4.5 * 5)
        // the textbook formula would give 0.95
        int[] x = [7, 8, 8, 9];
        double[] y = [1, 3, 2, 4];
        Assert.Equal(4.5 / Math.Sqrt(4.5 * 5), x.SpearmanCorrelation(y), precision: 14);

        // the example in the documentation of scipy.stats.spearmanr
        int[] rising = [1, 2, 3, 4, 5];
        int[] withTie = [5, 6, 7, 8, 7];
        Assert.Equal(0.8207826816681233, rising.SpearmanCorrelation(withTie), precision: 14);
    }

    [Fact]
    public void SpearmanCorrelation_WhenManyValuesTie_MatchesRanksFoundByCounting()
    {
        var random = new Random(1);
        for (var repeat = 0; repeat < 50; repeat++)
        {
            // 40 values from 0 to 7, so nearly all of them tie
            double[] x = [.. Enumerable.Range(0, 40).Select(_ => random.Next(8))];
            double[] y = [.. x.Select(value => value + random.Next(8))];

            Assert.Equal(CountRanks(x).Correlation(CountRanks(y)), x.SpearmanCorrelation(y), precision: 14);

            // neither other units nor a curve that always rises changes the order
            double[] curved = [.. x.Select(value => 1e9 + Math.Exp(value))];
            Assert.Equal(x.SpearmanCorrelation(y), curved.SpearmanCorrelation(y));
        }

        // a value comes after all the smaller ones, and halfway along those equal to it
        static double[] CountRanks(double[] values) =>
            [.. values.Select(value => values.Count(v => v < value) + (values.Count(v => v == value) + 1) / 2.0)];
    }

    [Fact]
    public void SpearmanCorrelation_WhenWholeNumbersAreHuge_StillTellsThemApart()
    {
        // as doubles these three are equal
        long[] ticks = [long.MaxValue - 2, long.MaxValue - 1, long.MaxValue];
        double[] y = [1, 3, 2];

        // 1 - 6 * 2 / (3 * (3^2 - 1)) = 0.5
        Assert.Equal(0.5, ticks.SpearmanCorrelation(y), precision: 14);
    }

    [Fact]
    public void SpearmanCorrelation_WhenThereIsNoAnswer_ThrowsNamingTheSeries()
    {
        double[] x = [1, 2, 3];
        double[] constant = [2, 2, 2];

        var errorX = Assert.Throws<CalculationException>(() => constant.SpearmanCorrelation(x));
        var errorY = Assert.Throws<CalculationException>(() => x.SpearmanCorrelation(constant));
        Assert.Contains("x does not vary", errorX.Message);
        Assert.Contains("y does not vary", errorY.Message);

        var notFinite = Assert.Throws<ArgumentException>("y", () => x.SpearmanCorrelation([1, double.NaN, 3]));
        Assert.Contains("y[1]", notFinite.Message);

        double[] one = [1];
        double[] empty = [];
        Assert.Throws<ArgumentException>("y", () => x.SpearmanCorrelation(one));
        Assert.Throws<ArgumentException>("x", () => one.SpearmanCorrelation(one));
        Assert.Throws<ArgumentException>("x", () => empty.SpearmanCorrelation(empty));
    }

    [Fact]
    public void KendallCorrelation_WhenWorkedOutByHand_CountsThePairs()
    {
        // of the 10 pairs of points only (10, 20) and (30, 40) have the larger y first, so (8 - 2) / 10
        double[] x = [10, 20, 30, 40, 50];
        double[] y = [0.2, 0.1, 0.4, 0.3, 0.5];

        Assert.Equal(0.6, x.KendallCorrelation(y), precision: 15);
        Assert.Equal(1, x.KendallCorrelation([1, 8, 27, 64, 125]));
        Assert.Equal(-1, x.KendallCorrelation([5, 4, 3, 2, 1]));
    }

    [Fact]
    public void KendallCorrelation_WhenThereAreTies_AgreesWithSciPy()
    {
        // of 10 pairs, 2 tie in x and 1 in y. Two pairs rise and 6 fall, so (2 - 6) / root(8 * 9)
        int[] x = [12, 2, 1, 12, 2];
        double[] y = [1, 4, 7, 1, 0];

        // the example in the documentation of scipy.stats.kendalltau
        Assert.Equal(-0.47140452079103173, x.KendallCorrelation(y), precision: 15);

        // the same ties in both still give 1, and the order of the points does not matter
        Assert.Equal(1, x.KendallCorrelation(x));
    }

    [Fact]
    public void KendallCorrelation_WhenManyValuesTie_MatchesComparingEveryPair()
    {
        var random = new Random(1);
        for (var points = 3; points < 60; points++)
        {
            double[] x = [100, 200, .. Enumerable.Range(2, points).Select(_ => random.Next(8))];
            double[] y = [.. x.Select(value => value + random.Next(8))];

            Assert.Equal(CompareEveryPair(x, y), x.KendallCorrelation(y), precision: 14);
        }

        static double CompareEveryPair(double[] x, double[] y)
        {
            var (score, untiedX, untiedY) = (0.0, 0.0, 0.0);
            for (var i = 0; i < x.Length; i++)
            {
                for (var j = 0; j < i; j++)
                {
                    score += Math.Sign(x[i] - x[j]) * Math.Sign(y[i] - y[j]);
                    untiedX += Math.Abs(Math.Sign(x[i] - x[j]));
                    untiedY += Math.Abs(Math.Sign(y[i] - y[j]));
                }
            }

            return score / Math.Sqrt(untiedX * untiedY);
        }
    }

    [Fact]
    public void KendallCorrelation_WhenThereAreMorePairsThanAnIntHolds_StillCountsThem()
    {
        // swap the halves of a rising line: a pair falls if its points are in different halves
        // that is n^2 / 4 of the n * (n - 1) / 2 pairs, so tau = 1 - n / (n - 1)
        const int N = 100_000;
        int[] x = [.. Enumerable.Range(0, N)];
        int[] y = [.. x.Select(value => (value + N / 2) % N)];

        Assert.Equal(1 - N / (N - 1.0), x.KendallCorrelation(y), precision: 14);
    }

    [Fact]
    public void KendallCorrelation_WhenThereIsNoAnswer_ThrowsNamingTheSeries()
    {
        double[] x = [1, 2, 3];
        double[] constant = [2, 2, 2];

        var errorX = Assert.Throws<CalculationException>(() => constant.KendallCorrelation(x));
        var errorY = Assert.Throws<CalculationException>(() => x.KendallCorrelation(constant));
        Assert.Contains("x does not vary", errorX.Message);
        Assert.Contains("y does not vary", errorY.Message);

        var notFinite = Assert.Throws<ArgumentException>("y", () => x.KendallCorrelation([1, double.NaN, 3]));
        Assert.Contains("y[1]", notFinite.Message);

        double[] one = [1];
        Assert.Throws<ArgumentException>("y", () => x.KendallCorrelation(one));
        Assert.Throws<ArgumentException>("x", () => one.KendallCorrelation(one));
    }

    private static void AssertTooLarge(string name, Func<object> calculate)
    {
        var error = Assert.Throws<CalculationException>(calculate);

        Assert.Contains($"The spread of {name} is too large", error.Message);
    }
}
