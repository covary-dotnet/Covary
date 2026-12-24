using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class BetaTests
{
    [Fact]
    public void Members_WhenAIsTwoAndBIsOne_MatchHandWorkedValues()
    {
        // the density is 2x, a line from 0 to 2, so the area below x is x^2
        var beta = new Beta(2, 1);

        Assert.Equal(1.6, beta.Density(0.8), 1e-14);
        Assert.Equal(0.64, beta.CumulativeProbability(0.8), 1e-14);
        Assert.Equal(0.36, beta.ProbabilityAbove(0.8), 1e-14);
        Assert.Equal(0.8, beta.Quantile(0.64), 1e-14);

        // the average of x is the area under 2x^2, which is 2/3, and that of x^2 is the area under 2x^3, 1/2
        Assert.Equal(2 / 3.0, beta.Mean, 1e-15);
        Assert.Equal(1 / 2.0 - 4 / 9.0, beta.Variance, 1e-15);
        Assert.Equal(Math.Sqrt(1 / 18.0), beta.StandardDeviation, 1e-15);
    }

    [Theory]
    [InlineData(new[] { 0.2, 0.7 }, 1.7253015874923008, 2.1208728665746877, 1e-13)]
    [InlineData(new[] { 0.1, 0.2, 0.4, 0.4, 0.6 }, 2.2053532715767214, 4.3279985473669400, 1e-13)]
    [InlineData(new[] { 0.01, 0.02, 0.05 }, 2.4379587071941035, 88.975431117494850, 1e-12)]
    [InlineData(new[] { 0.001, 0.002, 0.003 }, 5.3661353591663738, 2677.7535137002120, 1e-12)]
    [InlineData(new[] { 1e-9, 2e-9, 5e-9 }, 2.4981554626329426, 936808295.98176015, 1e-12)]
    [InlineData(new[] { 0.3, 0.3001 }, 25206600.023797721, 58801398.722403656, 1e-7)]
    public void Fit_WhenGivenAFewValues_SolvesBothEquations(double[] values, double a, double b, double accuracy)
    {
        // expected values are from solving the equations to 60 digits in Python's mpmath
        // the less the values vary, beside their distance from 0 and 1, the more digits cancel
        AssertFit(a, b, values, accuracy);
    }

    [Fact]
    public void Fit_WhenOneValueIsFarFromTheOthers_FindsAnAnswerFromAPoorStart()
    {
        // also from mpmath. The first steps go too far here, and in the second b is 5e10 times as large as a
        AssertFit(0.017748689441134919, 0.46577231238963829, [.. Enumerable.Repeat(0.1, 10), 1e-252], 1e-13);
        AssertFit(0.041568478077472839, 2080502306.4114568, [.. Enumerable.Repeat(1e-20, 1000), 2e-8], 1e-12);

        // here the mean and the variance give an a + b of 0
        const double NearOne = 0.9999999999999999;
        AssertFit(
            0.0023528769108910117, 0.010203556763379685, [1e-300, 1e-300, 1e-300, NearOne, NearOne, NearOne], 1e-13);
    }

    [Fact]
    public void Fit_WhenAAndBWouldBothBeHuge_SaysThatTheValuesDoNotVary()
    {
        var error = Assert.Throws<CalculationException>(() => Beta.Fit([0.3, 0.30001]));

        Assert.StartsWith("values do not vary enough", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(1.5)]
    public void Fit_WhenAValueIsNotBetweenZeroAndOne_NamesIt(double value)
    {
        var error = Assert.Throws<ArgumentException>("values", () => Beta.Fit([0.3, value]));

        Assert.StartsWith($"values[1] is {value}, but must be above 0 and below 1", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(0.3)]
    [InlineData(1)]
    public void Members_WhenAAndBAreOne_MatchTheUniform(double x)
    {
        var beta = new Beta(1, 1);
        var uniform = new Uniform(0, 1);

        Assert.Equal(uniform.Density(x), beta.Density(x), 1e-14);
        Assert.Equal(uniform.CumulativeProbability(x), beta.CumulativeProbability(x), 1e-14);
        Assert.Equal(uniform.ProbabilityAbove(x), beta.ProbabilityAbove(x), 1e-14);
        Assert.Equal(uniform.Mean, beta.Mean);
        Assert.Equal(uniform.Variance, beta.Variance, 1e-16);
    }

    [Fact]
    public void Density_WhenXIsAtAnEnd_DependsOnTheSettings()
    {
        // near 0 the density goes as x^(a - 1), and near 1 as (1 - x)^(b - 1)
        Assert.Equal(double.PositiveInfinity, new Beta(0.5, 3).Density(0));
        Assert.Equal(0, new Beta(0.5, 3).Density(1));
        Assert.Equal(double.PositiveInfinity, new Beta(3, 0.5).Density(1));

        // for an a of 1 the density is 3 * (1 - x)^2, and for a b of 1 it is 3 * x^2
        Assert.Equal(3, new Beta(1, 3).Density(0), 1e-15);
        Assert.Equal(3, new Beta(3, 1).Density(1), 1e-15);
    }

    [Fact]
    public void LogDensity_WhenTheDensityRoundsToZero_KeepsItsDigits()
    {
        // for a b of 1 the density is 500 * x^499
        var beta = new Beta(500, 1);

        Assert.Equal(0, beta.Density(0.001));
        Assert.Equal(Math.Log(500) + 499 * Math.Log(0.001), beta.LogDensity(0.001), 1e-11);
    }

    [Fact]
    public void ProbabilityAbove_WhenSmall_KeepsItsDigits()
    {
        // from mpmath, to 38 digits. 1 - CumulativeProbability(0.9) is 0
        Assert.Equal(4.34727253932438868e-47, new Beta(30, 70).ProbabilityAbove(0.9), 1e-58);
    }

    [Theory]
    [InlineData(0.05, 0.435625811710769715)]
    [InlineData(0.975, 0.890736556180901898)]
    public void Quantile_WhenComparedWithHighPrecisionValues_Agrees(double probability, double expected)
    {
        // from mpmath, to about 22 digits
        Assert.Equal(expected, new Beta(8, 4).Quantile(probability), 1e-14);
    }

    [Theory]
    [InlineData(0.05, 0.05)]
    [InlineData(0.5, 4)]
    [InlineData(4, 0.5)]
    [InlineData(1, 1e6)]
    [InlineData(1e6, 1e6)]
    public void Quantile_WhenProbabilityIsNearAnEnd_UndoesCumulativeProbability(double a, double b)
    {
        var beta = new Beta(a, b);

        foreach (var probability in new[] { 1e-9, 0.02, 0.5, 0.6 })
        {
            // near 1 the next double can be a step in probability, so check that the step contains the answer
            var x = beta.Quantile(probability);
            var slack = 1e-11 * probability;
            Assert.InRange(probability, beta.CumulativeProbability(Math.BitDecrement(x)) - slack,
                beta.CumulativeProbability(Math.BitIncrement(x)) + slack);
        }

        Assert.Equal(0, beta.Quantile(0));
        Assert.Equal(1, beta.Quantile(1));
    }

    [Fact]
    public void Quantile_WhenRoundingHidesTheProbabilityAskedFor_StillEnds()
    {
        // a standard deviation is 8e-10 here. The median is as close to the mean, 10 / 11, as doubles can show
        Assert.Equal(10 / 11.0, new Beta(1e17, 1e16).Quantile(0.5), 1e-15);
    }

    [Fact]
    public async Task Quantile_WhenAParameterIsTiny_IsAnEnd()
    {
        // all of the area is at the ends: all of it at 0 for the first beta, and a half at each end for the second
        Assert.Equal(0, new Beta(double.Epsilon, 2).Quantile(0.3));
        Assert.Equal(0, new Beta(1e-300, 1e-300).Quantile(0.3));
        Assert.Equal(1, new Beta(1e-300, 1e-300).Quantile(0.7));

        // a / b, where a search would start, rounds to 0 here, and from there it would never end
        var search = Task.Run(() => new Beta(1e-300, 1.7e308).Quantile(0.3));
        Assert.Equal(0, await search.WaitAsync(TimeSpan.FromSeconds(30), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task Probabilities_WhenBothParametersAreTooLarge_ThrowAndDoNotHang()
    {
        var limit = TimeSpan.FromSeconds(30);
        var stop = TestContext.Current.CancellationToken;
        var beta = new Beta(1e30, 1e30);

        var error = await Assert.ThrowsAsync<CalculationException>(
            () => Task.Run(() => beta.CumulativeProbability(0.5)).WaitAsync(limit, stop));
        Assert.Contains("neither can be above 1e20", error.Message);
        await Assert.ThrowsAsync<CalculationException>(() => Task.Run(() => beta.Quantile(0.3)).WaitAsync(limit, stop));
    }

    [Fact]
    public void Quantile_WhenItIsTooCloseToAnEndForADouble_IsThatEnd()
    {
        // for settings this small the share is nearly always close to 0 or to 1, here with a half each
        var beta = new Beta(0.001, 0.001);

        Assert.Equal(0, beta.Quantile(0.2));
        Assert.Equal(1, beta.Quantile(0.8));
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var beta = new Beta(2, 3);

        Assert.Equal(0, beta.Density(-0.1));
        Assert.Equal(0, beta.Density(1.1));
        Assert.Equal(double.NegativeInfinity, beta.LogDensity(-0.1));
        Assert.Equal(double.NegativeInfinity, beta.LogDensity(1.1));
        Assert.Equal(0, beta.CumulativeProbability(-0.1));
        Assert.Equal(1, beta.CumulativeProbability(1.1));
        Assert.Equal(1, beta.ProbabilityAbove(-0.1));
        Assert.Equal(0, beta.ProbabilityAbove(1.1));
        Assert.Equal(double.NaN, beta.Density(double.NaN));
        Assert.Equal(double.NaN, beta.LogDensity(double.NaN));
        Assert.Equal(double.NaN, beta.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(0.5, 0.5)]
    [InlineData(1, 3)]
    [InlineData(80, 40)]
    public void Sample_WhenDrawnManyTimes_MatchesCumulativeProbability(double a, double b)
    {
        const int Count = 100_000;
        var beta = new Beta(a, b);

        var draws = beta.Sample(new Random(1), Count);

        AssertMean(a / (a + b), draws.Average(), beta.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = beta.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenSettingsAreNearZero_IsStillAShare()
    {
        // both gammas round to 0 in about a quarter of these draws, and 0 / (0 + 0) is not a number
        const int Count = 10_000;
        var draws = new Beta(0.001, 0.001).Sample(new Random(1), Count);

        Assert.All(draws, draw => Assert.InRange(draw, 0, 1));
        AssertShare(0.5, draws.Count(draw => draw < 0.5), Count);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("a", () => new Beta(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("b", () => new Beta(1, setting));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Beta(2, 3).Quantile(probability));
    }

    private static void AssertFit(double a, double b, double[] values, double accuracy)
    {
        var fitted = Beta.Fit(values);

        Assert.Equal(a, fitted.A, accuracy * a);
        Assert.Equal(b, fitted.B, accuracy * b);
    }
}
