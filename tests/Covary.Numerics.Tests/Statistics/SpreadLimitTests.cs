using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

/// <summary>
/// Values that vary by less than 1e-15 of their size may differ only by rounding, and are refused. These tests stand
/// right below and right above that, where each answer is known from hand working.
/// </summary>
public class SpreadLimitTests
{
    // powers of 2, so that a whole number of gaps between doubles is exact. 2^-20 is about 1e-6, and 2^33 about 1e10
    // a gap is 2.2e-16 of each, so 4 of them are 0.9e-15 of the size, and 5 are 1.1e-15
    private static readonly double[] Sizes = [Math.Pow(2, -20), 1, Math.Pow(2, 20), Math.Pow(2, 33)];

    private static double Gap(double size) => Math.BitIncrement(size) - size;

    // with 2 degrees of freedom, the area beyond -t and t is 1 - t / root(2 + t^2). Here t = root(3)
    private static readonly double PValueOfRootThree = 1 - Math.Sqrt(3 / 5.0);

    // for size, size + step and size + 2 * step, the mean is size + step and the deviation is the step
    private static double[] Three(double size, double step) => [size, size + step, size + 2 * step];

    /// <summary>Calls that refuse this many gaps, answer one more, and then give the expected number.</summary>
    private static readonly (string Name, int Refused, Func<double, double, double> Call, double Expected)[] Calls =
    [
        // the mean is one step above the size, which is root(3) standard errors
        ("OneSampleT", 4, (s, d) => HypothesisTest.OneSampleT(Three(s, d), s).Statistic, Math.Sqrt(3)),
        ("OneSampleT p", 4, (s, d) => HypothesisTest.OneSampleT(Three(s, d), s).PValue, PValueOfRootThree),
        ("PairedT", 4, (s, d) => HypothesisTest.PairedT(Three(s, d), [s, s, s]).Statistic, Math.Sqrt(3)),

        // the second group never varies, so the first alone decides
        ("WelchT", 4, (s, d) => HypothesisTest.WelchT(Three(s, d), [s, s, s]).PValue, PValueOfRootThree),
        ("WelchT, second", 4, (s, d) => HypothesisTest.WelchT([s, s, s], Three(s, d)).PValue, PValueOfRootThree),
        ("PooledT", 4, (s, d) => HypothesisTest.PooledT(Three(s, d), [s, s, s]).Statistic, Math.Sqrt(3)),

        // two groups that are one step apart: t = step / root(2 / 3 * step^2), and f is its square
        ("WelchAnova", 4, (s, d) => HypothesisTest.WelchAnova([Three(s, d), Three(s + d, d)]).Statistic, 1.5),
        ("OneWayAnova", 4, (s, d) => HypothesisTest.OneWayAnova([Three(s, d), Three(s + d, d)]).Statistic, 1.5),
        ("Tukey", 4, (s, d) => HypothesisTest.Tukey([Three(s, d), Three(s + d, d)], 0.9)[0].Difference / d, -1),
        ("GamesHowell", 4,
            (s, d) => HypothesisTest.GamesHowell([Three(s, d), Three(s + d, d)], 0.9)[0].Difference / d, -1),

        // the distances from the medians are 1 0 1 and 2 0 2 steps, with variances of 1/3 and 4/3 around 2/3 and 4/3
        // so f = 3 * 2 * (1/3)^2 / (5/6) = 0.8. Within the groups, the deviation is only root(5/6) = 0.91 steps
        ("Levene", 4, (s, d) => HypothesisTest.Levene([Three(s, d), Three(s, 2 * d)]).Statistic, 0.8),

        // the squared distances add up to 2 steps^2. With 2 degrees of freedom, the area above 2 is exp(-1)
        ("OneSampleVariance", 4,
            (s, d) => HypothesisTest.OneSampleVariance(Three(s, d), d == 0 ? 1 : d * d).PValue, 2 / Math.E),

        // the fourth value is 999 steps from the mean of the others, and that has a variance of 4/3 steps^2
        ("Grubbs", 4, (s, d) => HypothesisTest.Grubbs([.. Three(s, d), s + 1000 * d]).PValue,
            4 * (1 - 1 / Math.Sqrt(1 + 2 / (999 * 999 * 0.75)))),

        // the middle value is at the mean, so neighbours have nothing in common. This one divides by n and not by
        // n - 1, which makes the deviation root(2/3) = 0.82 steps
        ("LjungBox", 5, (s, d) => HypothesisTest.LjungBox(Three(s, d), 1).PValue, 1),

        ("ShapiroWilk", 4, (s, d) => HypothesisTest.ShapiroWilk(Three(s, d), new Random(1), 1).Statistic, 1),
        ("Correlation of x", 4, (s, d) => Three(s, d).Correlation<double, double>([1, 2, 3]), 1),
        ("Correlation of y", 4, (s, d) => new double[] { 3, 2, 1 }.Correlation(Three(s, d).AsSpan()), -1),
        ("PrincipalComponents", 4, (s, d) => PrincipalComponents.Fit(
            Matrix<double>.FromColumns(Three(s, d)), standardize: true).ProportionOfVariance[0], 1),
        ("CohensD", 4, (s, d) => EffectSize.CohensD(Three(s, d), Three(s + d, d), 0.95).Value, -1),

        // for a confidence of 0.6 and 2 degrees of freedom, t = 0.6 * root(2) / root(1 - 0.6^2)
        ("ForMean", 4,
            (s, d) => WidthInSteps(ConfidenceInterval.ForMean(Three(s, d), 0.6), d), 1.5 * Math.Sqrt(2 / 3.0)),
        ("ForDifferenceOfMeans", 4, (s, d) => WidthInSteps(
            ConfidenceInterval.ForDifferenceOfMeans(Three(s, d), [s, s, s], 0.6), d), 1.5 * Math.Sqrt(2 / 3.0))
    ];

    private static double WidthInSteps(ConfidenceInterval interval, double step) =>
        (interval.Upper - interval.Lower) / step;

    [Fact]
    public void Tests_WhenTheValuesVaryByFourGapsBetweenDoubles_Throw()
    {
        foreach (var (name, refused, call, _) in Calls)
        {
            foreach (var size in Sizes)
            {
                foreach (var gaps in new[] { 0, 1, refused })
                {
                    var step = gaps * Gap(size);
                    var error = Record.Exception(() => call(size, step));

                    Assert.True(error is CalculationException, $"{name} of steps of {step:R} from {size:R}: {error}");
                    Assert.Matches("not vary|the same", error.Message);

                    // it speaks of what the caller passed, and not of the correlation that some tests are made of
                    if (!name.StartsWith("Correlation"))
                        Assert.DoesNotContain("to have a correlation", error.Message);
                }
            }
        }
    }

    [Fact]
    public void Tests_WhenTheValuesVaryByALittleMore_GiveTheKnownAnswer()
    {
        foreach (var (name, refused, call, expected) in Calls)
        {
            foreach (var size in Sizes)
            {
                // right above the limit, and then plain values
                foreach (var step in new[] { (refused + 1) * Gap(size), size })
                {
                    // the ends of an interval are near the size, and round by up to half a gap each
                    var rounding = name.StartsWith("For") ? Gap(size) / step : 0;
                    var actual = call(size, step);

                    Assert.True(
                        Math.Abs(actual - expected) <= 1e-9 + rounding,
                        $"{name} of steps of {step:R} from {size:R} gave {actual:R}, and not {expected:R}");
                }
            }
        }
    }

    [Fact]
    public void PooledTests_WhenOneGroupIsFarLarger_CompareWithItsRounding()
    {
        // the first group has a deviation of one step and the second of 0, so together it is root(1/2) steps
        foreach (var size in new[] { 1e-6, 1, 1e6 })
        {
            double[][] Groups(double step) => [Three(0, step * size), [size, size, size]];

            Assert.Throws<CalculationException>(() => HypothesisTest.OneWayAnova(Groups(1.3e-15)));
            Assert.Throws<CalculationException>(() => HypothesisTest.Tukey(Groups(1.3e-15), 0.9));
            Assert.InRange(HypothesisTest.OneWayAnova(Groups(1.6e-15)).PValue, 0, 1e-50);
            Assert.Equal(-size, HypothesisTest.Tukey(Groups(1.6e-15), 0.9)[0].Difference, 1e-9 * size);
        }
    }

    [Fact]
    public void Bootstrap_WhenResamplesVaryByAFewGaps_ThrowsOnlyBelowTheLimit()
    {
        // the statistic is the size, or a little more, about half of the time each. So the middle 90% of the estimates
        // reaches from one to the other
        foreach (var size in Sizes)
        {
            var gap = Gap(size);
            ConfidenceInterval Interval(double step) => Bootstrap.ConfidenceIntervalFor<double>(
                [0, 1], x => x[0] == 1 ? size + step : size, 0.9, new Random(1), resamples: 200);

            foreach (var gaps in new[] { 0, 1, 4 })
                Assert.Contains(
                    "Every resample", Assert.Throws<CalculationException>(() => Interval(gaps * gap)).Message);

            foreach (var step in new[] { 5 * gap, size / 1024, size })
                Assert.Equal((size, size + step), (Interval(step).Lower, Interval(step).Upper));
        }
    }

    [Theory]
    [InlineData(0.5, 4)]
    [InlineData(0.95, 40)]
    [InlineData(0.9999, 20_000)]
    [InlineData(1 - 1e-7, 20_000_000)]
    public void Bootstrap_WhenThereIsOneResampleTooFew_Throws(double confidence, int needed)
    {
        // 2 / (1 - confidence) leaves one resample beyond each end
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => Bootstrap.ConfidenceIntervalFor<double>(
            [1, 2, 3], x => x[0], confidence, new Random(1), needed - 1));

        Assert.Contains($"at least {needed} resamples", error.Message);
    }

    [Fact]
    public void ScaleAndBandwidth_WhenTheValuesVaryByAFewGaps_ChangeAtTheSameLimit()
    {
        foreach (var size in Sizes)
        {
            var gap = Gap(size);

            Assert.Equal(1, Scaling.Fit(Three(size, 4 * gap)).Scale);
            Assert.Equal(5 * gap, Scaling.Fit(Three(size, 5 * gap)).Scale, 1e-9 * gap);

            // the deviation is 8 gaps, and so is the distance between the quartiles, 8 / 1.34 of a deviation
            Assert.Throws<CalculationException>(() => DensityEstimate.Fit(Three(size, 4 * gap)));
            Assert.Equal(
                0.9 * 8 / 1.34 * Math.Pow(3, -0.2) * gap,
                DensityEstimate.Fit(Three(size, 8 * gap)).Bandwidth,
                1e-9 * gap);

            // here the quartiles are only 4 gaps apart, which may be rounding, so the deviation decides
            double[] wide = [size, size + 48 * gap, size + 50 * gap, size + 52 * gap, size + 100 * gap];
            var deviation = Math.Sqrt((2 * 2500 + 2 * 4) / 4.0);
            Assert.Equal(
                0.9 * deviation * Math.Pow(5, -0.2) * gap, DensityEstimate.Fit(wide).Bandwidth, 1e-9 * gap);
        }
    }
}
