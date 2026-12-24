using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class BootstrapTests
{
    [Theory]
    [InlineData(0.4, 2, 2)] // leaves out 0.3 on each side, so it reaches neither the 1s nor the 9s
    [InlineData(0.6, 1, 9)] // leaves out 0.2, which is less than 7/27
    public void ConfidenceIntervalFor_WhenEveryResampleCanBeListed_EndsWhereTheirMediansDo(
        double confidence, double lower, double upper)
    {
        // three draws from 1, 2, 9 have a median of 1 if at least two of them are 1
        // there are 27 resamples, and 7 of those: 1 1 1, and three orders each of 1 1 2 and 1 1 9
        // the same goes for 9, so the medians are 1, 2 and 9 with probabilities 7/27 = 0.26, 13/27 and 7/27
        double[] sample = [1, 2, 9];

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Median(), confidence, new Random(1));

        Assert.Equal(new ConfidenceInterval(lower, upper, confidence), interval);
    }

    [Theory]
    [InlineData(500, 25, 975)] // in the middle of the resamples, so nothing moves
    [InlineData(700, 180.802228971069, 998.683471458537)]
    [InlineData(100, 0.00311367181709385, 274.722536115934)]
    public void ConfidenceIntervalFor_WhenTheSampleIsNotInTheMiddle_MovesBothEnds(
        double ofSample, double lower, double upper)
    {
        // the statistic of the sample comes first, and then a count gives the resamples 0 to 1,000
        // for 700, a share of 700.5 / 1001 is below, so bias = quantile(0.6998) = 0.5238 on the scale of a normal
        // the lower end is then at the share below 2 * 0.5238 - 1.96, which is 0.18. The digits are from mpmath
        var values = new Queue<double>([ofSample, .. Enumerable.Range(0, 1_001)]);

        var interval = Bootstrap.ConfidenceIntervalFor(
            [1, 2], _ => values.Dequeue(), 0.95, new Random(1), resamples: 1_001);

        Assert.Equal(lower, interval.Lower, precision: 8);
        Assert.Equal(upper, interval.Upper, precision: 8);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenResamplesVaryLessThanTheSample_CorrectsForThat()
    {
        // three draws from 0, 3, 3 are all equal with probability (1 + 8) / 27 = 1/3, and otherwise their variance is
        // 2, as that of the sample. Counting ties as half, a share of 2/3 is below, so bias = quantile(2/3) = 0.43
        // the middle 50% then starts at the share below 0.86 - 0.67, which is 0.57 and more than 1/3. Without the
        // correction it starts at 0.25, where the variance is 0
        double[] sample = [0, 3, 3];

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.PopulationVariance(), 0.5, new Random(1));

        Assert.Equal(new ConfidenceInterval(2, 2, 0.5), interval);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenDifferentEstimatesAreClose_TellsThemApart()
    {
        // the variances 0 and 2 of the test above, moved up by 1e13. The middle 50% still starts at the 2
        double[] sample = [0, 3, 3];

        var interval = Bootstrap.ConfidenceIntervalFor(
            sample, x => 1e13 + x.PopulationVariance(), 0.5, new Random(1));

        Assert.Equal(new ConfidenceInterval(1e13 + 2, 1e13 + 2, 0.5), interval);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(0, 1e100)] // other units
    [InlineData(0.4, 1)] // the statistic of the sample is 0, but for rounding
    public void ConfidenceIntervalFor_WhenEqualEstimatesRoundDifferently_CountsThemAsEqual(double origin, double unit)
    {
        // the number of 1s in a resample is binomial, with 10 draws and p = 0.4. By hand, 38.2% have fewer than 4 and
        // 25.1% have 4, so bias = quantile(0.382 + 0.251 / 2) = 0.02, and the ends are at the shares 0.027 and 0.977
        // at most 0 has the probability 0.006, 1 has 0.046, 6 has 0.945 and 7 has 0.988, so the ends are 1 and 7
        double[] sample = [0, 0, 0, unit, unit, unit, unit, 0, 0, 0];

        var interval = Bootstrap.ConfidenceIntervalFor(
            sample, x => x.Mean() - unit * origin, 0.95, new Random(1));

        Assert.Equal(0.1 - origin, interval.Lower / unit, tolerance: 1e-12);
        Assert.Equal(0.7 - origin, interval.Upper / unit, tolerance: 1e-12);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenTheSampleIsInAnotherOrder_CountsTheSameEstimatesAsEqual()
    {
        // the ten answers of the test above, starting from each of them in turn
        double[] answers = [0, 0, 0, 1, 1, 1, 1, 0, 0, 0];

        for (var first = 0; first < answers.Length; first++)
        {
            double[] sample = [.. answers[first..], .. answers[..first]];
            var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(1));

            Assert.Equal(0.1, interval.Lower, tolerance: 1e-12);
            Assert.Equal(0.7, interval.Upper, tolerance: 1e-12);
        }
    }

    [Fact]
    public void ConfidenceIntervalFor_ForEveryShareOfTenAnswers_EndsOneAnswerAwayOnEachSide()
    {
        // the number of 1s in a resample is binomial, which gives the shares of both ends, as above. Worked out in
        // Python for 1 to 9 of them in the sample, the ends at 55% are always one 1 less and one 1 more
        Assert.All(Enumerable.Range(1, 9), ones =>
        {
            double[] answers = [.. Enumerable.Range(0, 10).Select(i => (i + 3) % 10 < ones ? 1.0 : 0)];

            // two ways to the same share, which round differently
            foreach (var share in new Func<double[], double>[] { x => x.Mean(), x => x.Sum() / 10 })
            {
                var interval = Bootstrap.ConfidenceIntervalFor(answers, share, 0.55, new Random(1));

                Assert.Equal((ones - 1) / 10.0, interval.Lower, tolerance: 1e-12);
                Assert.Equal((ones + 1) / 10.0, interval.Upper, tolerance: 1e-12);
            }
        });
    }

    [Theory]
    [InlineData(5, 0, 0.1)] // ratings, where many estimates are equal
    [InlineData(1_000, 0, 0.01)] // hardly any are
    [InlineData(5, 1000.1, 1)] // the total is much larger than the statistic, and rounds by more
    [InlineData(5, -0.3, 0.1)] // some values are negative or 0
    [InlineData(5, 0, 1e-100)]
    public void ConfidenceIntervalFor_WhenWholeNumbersAreMovedAndScaled_MovesAndScalesTheInterval(
        int largest, double start, double unit)
    {
        // totals of whole numbers are exact, so equal estimates are equal there. The same seed draws the same resamples
        var random = new Random(1);
        for (var i = 0; i < 25; i++)
        {
            var whole = new int[random.Next(3, 12)];
            for (var j = 0; j < whole.Length; j++) whole[j] = random.Next(1, largest + 1);
            double[] sample = [.. whole.Select(value => start + unit * value)];
            var n = whole.Length;

            var total = Bootstrap.ConfidenceIntervalFor(whole, x => x.Sum(), 0.9, new Random(i), resamples: 500);
            var mean = Bootstrap.ConfidenceIntervalFor(
                sample, x => x.Sum() / n - start, 0.9, new Random(i), resamples: 500);
            AssertInterval(total.Lower / n, total.Upper / n, mean, unit);

            // n^2 * variance = n * sum(x^2) - sum(x)^2
            var squares = Bootstrap.ConfidenceIntervalFor(
                whole, x => n * x.Sum(v => v * v) - x.Sum() * x.Sum(), 0.9, new Random(i), resamples: 500);
            var variance = Bootstrap.ConfidenceIntervalFor(
                sample, x => x.PopulationVariance(), 0.9, new Random(i), resamples: 500);
            AssertInterval(squares.Lower / n / n, squares.Upper / n / n, variance, unit * unit);
        }

        void AssertInterval(double lower, double upper, ConfidenceInterval actual, double scale)
        {
            Assert.Equal(lower, actual.Lower / scale, tolerance: 1e-9 * largest * largest);
            Assert.Equal(upper, actual.Upper / scale, tolerance: 1e-9 * largest * largest);
        }
    }

    [Theory]
    [InlineData(100, 1.5e-8, 1000 + 1.5e-8)] // the quartiles are 200 apart, so 2e-8 is allowed
    [InlineData(100, -1.5e-8, 1000 - 1.5e-8)]
    [InlineData(100, 3e-8, 900)]
    [InlineData(100, -3e-8, 1100)]
    [InlineData(0.001, 8e-12, 1000 + 8e-12)] // they are close, so 1e-14 of the 1000 is allowed, which is 1e-11
    [InlineData(0.001, -8e-12, 1000 - 8e-12)]
    [InlineData(0.001, 2e-11, 999.999)]
    [InlineData(0.001, -2e-11, 1000.001)]
    public void ConfidenceIntervalFor_WhenEstimatesAreAlmostEqual_AllowsOnlyForRounding(
        double distance, double gap, double expected)
    {
        // the sample gives 1000, and 40 of the resamples 1000 + gap, with 30 below and 30 above. If those 40 are equal,
        // half are below, and the middle 30% is among them. Otherwise 30 or 70 are below, and both ends move out of
        // them. The ten wild estimates must not change that
        double[] resamples =
        [
            .. Enumerable.Repeat(-1e15, 5), .. Enumerable.Repeat(1000 - distance, 25),
            .. Enumerable.Repeat(1000 + gap, 40),
            .. Enumerable.Repeat(1000 + distance, 25), .. Enumerable.Repeat(1e15, 5)
        ];
        var values = new Queue<double>([1000, .. resamples]);

        var interval = Bootstrap.ConfidenceIntervalFor(
            [1, 2], _ => values.Dequeue(), 0.3, new Random(1), resamples: 100);

        Assert.Equal(new ConfidenceInterval(expected, expected, 0.3), interval);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenAFewEstimatesAreHuge_StillTellsTheOthersApart()
    {
        // a resample of one repeated value has a deviation of 0, or about 1e-16 after rounding, and a ratio of 1e15
        // listing all 6^6 resamples in fractions, 32% have a smaller ratio than the sample and 3% the same. So the ends
        // are at the shares 0.002 and 0.846, which are 2.74 and 6.61
        double[] sample = [1.6, 1.8, 2.3, 2.5, 2.3, 3.2];

        var interval = Bootstrap.ConfidenceIntervalFor(sample, MeanOverDeviation, 0.95, new Random(1));

        Assert.Equal(2.74, interval.Lower, tolerance: 0.1);
        Assert.Equal(6.61, interval.Upper, tolerance: 0.1);

        static double MeanOverDeviation(double[] x)
        {
            var mean = x.Average();
            return mean / Math.Sqrt(x.Sum(value => (value - mean) * (value - mean)) / (x.Length - 1));
        }
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenEveryResampleGivesTheSame_Throws()
    {
        // no wait is over 30 minutes yet, which does not show that none ever will be
        double[] waits = [4, 11, 2, 25, 7, 18, 3, 9];

        var error = Assert.Throws<CalculationException>(() => Bootstrap.ConfidenceIntervalFor(
            waits, x => (double)x.Count(wait => wait > 30) / x.Length, 0.95, new Random(1)));

        Assert.Contains("Every resample gives 0, as the sample does", error.Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public void ConfidenceIntervalFor_WhenResamplesDifferOnlyByRounding_Throws(int sign)
    {
        // every ratio is 0.8, but the sample gives 0.8000000000000003, and each of these resamples a little less
        (double Price, double Weight)[] sample = [(0.8, 1), (0.72, 0.9), (3.04, 3.8), (2.56, 3.2)];

        var error = Assert.Throws<CalculationException>(() => Bootstrap.ConfidenceIntervalFor(
            sample, x => sign * x.Sum(item => item.Price) / x.Sum(item => item.Weight), 0.95, new Random(1),
            resamples: 200));

        Assert.Contains("as the sample does", error.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsTheMeanOfALargeSample_AgreesWithTheFormula()
    {
        var sample = Normal.FromStandardDeviation(170, 10).Sample(new Random(1), 1_000);

        var expected = ConfidenceInterval.ForMean(sample, 0.95);
        var actual = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(2));

        // the end is the 2.5% quantile of 10,000 resamples. That share varies by root(0.025 * 0.975 / 10,000) = 0.0016
        // the density there is 0.058 per standard error, so the end moves by 0.0016 / 0.058 = 0.027 standard errors
        // allow 5 of those, and the standard error is 10 / root(1,000)
        var tolerance = 5 * 0.027 * 10 / Math.Sqrt(1_000);
        Assert.Equal(expected.Lower, actual.Lower, tolerance);
        Assert.Equal(expected.Upper, actual.Upper, tolerance);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenRepeatedForManySamples_ContainsTheTrueMedianAsOftenAsCounted()
    {
        // for 11 values, the interval runs from the 3rd smallest to the 3rd largest, because the median of a resample
        // is one of the 2 smallest with probability 0.007 and one of the 3 smallest with 0.051, either side of 0.025
        // it misses the true median when at most 2 of the 11 values fall on one side of it. Each side is as likely as
        // the other, so that is 2 * (1 + 11 + 55) / 2^11 = 0.065. This holds for any shape, such as waiting times
        const int Samples = 1_000;
        var waits = new Exponential(1);
        var random = new Random(1);

        // half of the waits are below log(2) / rate
        var hits = 0;
        for (var i = 0; i < Samples; i++)
        {
            var sample = waits.Sample(random, 11);
            var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Median(), 0.95, random, resamples: 1_000);
            if (interval.Lower <= Math.Log(2) && Math.Log(2) <= interval.Upper) hits++;
        }

        AssertShare(1 - 2 * (1 + 11 + 55) / 2048.0, hits, Samples);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenObservationsHaveTwoParts_KeepsThemTogether()
    {
        // every price is twice the weight. Drawing the two separately would pair them up wrongly
        (double Price, double Weight)[] sample = [(2, 1), (6, 3), (16, 8)];

        Bootstrap.ConfidenceIntervalFor(sample, MeanPrice, 0.95, new Random(1));

        static double MeanPrice((double Price, double Weight)[] items)
        {
            Assert.All(items, item => Assert.Equal(2 * item.Weight, item.Price));
            return items.Average(item => item.Price);
        }
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsTheMaximum_MissesTheTrueOne()
    {
        // the numbers go up to 1, but the largest of 50 is below that, and a resample cannot go beyond it
        var sample = new Uniform(0, 1).Sample(new Random(1), 50);

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Max(), 0.95, new Random(2));

        Assert.Equal(sample.Max(), interval.Upper);
        Assert.True(interval.Upper < 1);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenSeedIsTheSame_GivesTheSameIntervalAndLeavesTheSampleInOrder()
    {
        double[] sample = [5, 1, 3];

        var once = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.9, new Random(1));
        var again = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.9, new Random(1));

        Assert.Equal(once, again);
        Assert.Equal([5, 1, 3], sample);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenGivenOneValue_Throws()
    {
        double[] sample = [5];

        Assert.Throws<ArgumentException>(
            "sample", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(1)));
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsNotFinite_ThrowsWithItsValue()
    {
        double[] sample = [1, 2];

        var ofSample = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, _ => double.NaN, 0.95, new Random(1)));
        var ofResample = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, x => 1 / (x[1] - x[0]), 0.95, new Random(1)));

        Assert.Contains("statistic of the sample is NaN", ofSample.Message);
        Assert.Contains("the same value every time", ofResample.Message);
    }

    [Theory]
    [InlineData(1, "Every resample gives less than the sample, 20")]
    [InlineData(-1, "Every resample gives more than the sample, -20")]
    public void ConfidenceIntervalFor_WhenEveryResampleIsOnOneSide_Throws(int sign, string message)
    {
        // all 20 values are different, and one resample in 40 million has them all
        double[] sample = [.. Enumerable.Range(1, 20)];

        var error = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, x => sign * x.Distinct().Count(), 0.95, new Random(1)));

        Assert.Contains(message, error.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenAResampleHasNoAnswer_SaysThatItWasAResample()
    {
        // these have a correlation, but 1 in 9 resamples is one pair three times, which has none
        (double X, double Y)[] sample = [(1, 2), (2, 1), (3, 5)];
        double Correlation((double X, double Y)[] pairs) =>
            pairs.Select(pair => pair.X).ToArray().Correlation(pairs.Select(pair => pair.Y).ToArray());

        Assert.True(double.IsFinite(Correlation(sample)));
        var exception = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, Correlation, 0.95, new Random(1)));

        Assert.Contains("resample", exception.Message);
        Assert.Contains("x does not vary", exception.InnerException?.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenTheStatisticHasAMistake_LeavesItsExceptionAlone()
    {
        double[] sample = [1, 2];

        // 95 should be 0.95
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Quantile(95), 0.95, new Random(1)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(95)]
    [InlineData(double.NaN)]
    public void ConfidenceIntervalFor_WhenConfidenceIsNotInsideZeroToOne_Throws(double confidence)
    {
        double[] sample = [1, 2];

        Assert.Throws<ArgumentOutOfRangeException>(
            "confidence", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), confidence, new Random(1)));
    }

    [Theory]
    [InlineData(0.5, 4)] // leaves out a quarter on each side, which is one resample in 4
    [InlineData(0.95, 40)]
    [InlineData(0.99, 200)]
    [InlineData(0.9999, 20_000)]
    public void ConfidenceIntervalFor_WhenNoResampleIsExpectedBeyondAnEnd_ThrowsWithHowManyAreNeeded(
        double confidence, int needed)
    {
        double[] sample = [1, 2, 9];
        ConfidenceInterval With(int resamples) =>
            Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), confidence, new Random(1), resamples);

        var error = Assert.Throws<ArgumentOutOfRangeException>("resamples", () => With(needed - 1));

        Assert.Contains($"needs at least {needed} resamples", error.Message);
        Assert.Equal(confidence, With(needed).Confidence);
        Assert.Throws<ArgumentOutOfRangeException>("resamples", () => With(0));
    }
}
