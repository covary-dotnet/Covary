using System.Globalization;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

namespace Covary.Numerics.Tests.Sampling;

public class DrawsTests
{
    [Fact]
    public void Quantile_WhenDrawsAreEnoughForTheMean_StillNeeds50BeyondIt()
    {
        // 4,000 draws of one unknown are worth about 830 independent ones, and only 21 of those lie below 2.5%
        var draws = StandardNormal(seed: 1, drawsPerChain: 1_000);

        Assert.Equal(0, draws.Mean(First), 0.2);
        Assert.Equal(0, draws.Quantile(First, 0.5), 0.2);
        var error = Assert.Throws<CalculationException>(() => draws.Quantile(First, 0.025));

        Assert.Matches("2000 are needed. Try drawsPerChain: [0-9]+, and then a longer warmUpPerChain", error.Message);
        Assert.Contains("? too few draws lie beyond this end", draws.ToString());
    }

    [Fact]
    public void EffectiveDraws_WhenManyRunsAreRepeated_SaysHowFarTheirMeansAreOff()
    {
        // the mean of n independent draws has a variance of 1 / n. So mean^2 * n is 1 on average, and the average of 50
        // runs has a deviation of root(2 / 50) = 0.2. Allow 3
        const int runs = 50;
        var average = Enumerable.Range(0, runs).Average(seed =>
        {
            var draws = StandardNormal(seed, drawsPerChain: 400);
            return Math.Pow(draws.Values(First).Average(), 2) * draws.EffectiveDraws(First);
        });

        Assert.Equal(1, average, 0.6);
    }

    [Fact]
    public void Mean_WhenChainsAreInDifferentPlaces_ThrowsAndSaysWhich()
    {
        // two peaks 40 deviations apart. A chain stays on the one where it starts, and these four do not all agree
        double LogDensity(Vector<double> p) => -p[0] * p[0] / 2 - Math.Pow(Math.Abs(p[1]) - 20, 2) / 2;
        var draws = Metropolis.Sample(
            LogDensity, [0, 0], [1, 20], new Random(1), drawsPerChain: 1_000, warmUpPerChain: 1_000);

        var error = Assert.Throws<CalculationException>(() => draws.Mean(First));

        Assert.Contains("because p[1] has not settled", error.Message);
        Assert.Throws<CalculationException>(() => draws.Probability(p => p[0] > 0));
        Assert.Throws<CalculationException>(() => draws.Quantile(First, 0.5));
        Assert.InRange(draws.EffectiveDraws(p => p[1]), 1, 10);
        Assert.Contains("not settled", draws.ToString());
    }

    [Fact]
    public void StandardDeviation_WhenChainsAgreeOnlyOnTheMiddle_Throws()
    {
        // half of the area is in a spike at 0 that is 10,000 times narrower. A chain in it stays there
        double LogDensity(Vector<double> p) =>
            Math.Log(Math.Exp(-p[0] * p[0] / 2) + 1e4 * Math.Exp(-1e8 * p[0] * p[0] / 2));
        var draws = Metropolis.Sample(LogDensity, [0], [1], new Random(1), drawsPerChain: 2_000);

        Assert.Throws<CalculationException>(() => draws.StandardDeviation(First));
    }

    [Fact]
    public void Probability_WhenAConditionIsNeverTrue_IsZero()
    {
        Assert.Equal(0, StandardNormal(seed: 1, drawsPerChain: 1_000).Probability(p => p[0] > 100));
    }

    [Fact]
    public void Values_WhenTheFunctionChangesItsDraw_KeepsTheDraws()
    {
        var draws = StandardNormal(seed: 1, drawsPerChain: 100);
        var before = draws.Values(First);

        draws.Values(p => p[0] = 1000);

        Assert.Equal(400, before.Length);
        Assert.Equal(before, draws.Values(First));
    }

    [Fact]
    public void ToString_WhenTheCultureHasADecimalComma_StillWritesAPoint()
    {
        var culture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");

            var table = StandardNormal(seed: 1, drawsPerChain: 1_000).ToString();

            Assert.StartsWith("p[0]", table.Split('\n')[1]);
            Assert.DoesNotContain(",", table.Split('\n')[1]);
        }
        finally
        {
            CultureInfo.CurrentCulture = culture;
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotInsideZeroToOne_Throws(double probability)
    {
        var draws = StandardNormal(seed: 1, drawsPerChain: 100);

        Assert.Throws<ArgumentOutOfRangeException>(() => draws.Quantile(First, probability));
    }

    private static double First(Vector<double> p) => p[0];

    private static Draws StandardNormal(int seed, int drawsPerChain) =>
        Metropolis.Sample(
            p => -p[0] * p[0] / 2, [0], [1], new Random(seed), drawsPerChain: drawsPerChain, warmUpPerChain: 1_000);
}
