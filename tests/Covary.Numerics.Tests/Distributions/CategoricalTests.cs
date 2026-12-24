using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class CategoricalTests
{
    [Fact]
    public void Members_WhenThereAreThreeOptions_MatchHandWorkedValues()
    {
        var choice = new Categorical([2, 5, 3]);

        Assert.Equal(0.2, choice.Probability(0), 1e-16);
        Assert.Equal(0.5, choice.Probability(1), 1e-16);
        Assert.Equal(Math.Log(0.3), choice.LogProbability(2), 1e-15);
        Assert.Equal(0.7, choice.CumulativeProbability(1), 1e-15);
        Assert.Equal(0.3, choice.ProbabilityAbove(1), 1e-15);
        Assert.Equal(1, choice.Quantile(0.6));

        // 0.5 + 2 * 0.3 = 1.1, and 0.5 + 4 * 0.3 - 1.1^2 = 0.49
        Assert.Equal(1.1, choice.Mean, 1e-15);
        Assert.Equal(0.49, choice.Variance, 1e-15);
        Assert.Equal(0.7, choice.StandardDeviation, 1e-15);
    }

    [Fact]
    public void Probability_WhenThereIsNoSuchOption_IsZero()
    {
        var choice = new Categorical([2, 5, 3]);

        Assert.Equal(0, choice.Probability(-1));
        Assert.Equal(0, choice.Probability(3));
        Assert.Equal(double.NegativeInfinity, choice.LogProbability(3));
        Assert.Equal(0, choice.CumulativeProbability(-1));
        Assert.Equal(1, choice.CumulativeProbability(3));
        Assert.Equal(1, choice.ProbabilityAbove(-1));
        Assert.Equal(0, choice.ProbabilityAbove(3));
    }

    [Fact]
    public void Quantile_WhenTheProbabilityIsReachedExactly_DoesNotGoOnToTheNextValue()
    {
        // of 12 equal options, 0 to 4 have a probability of 5/12, so the quantile of 5/12 is 4. Adding 1/12 five times
        // gives 0.41666666666666663, which is just below 5/12, but that is only rounding
        for (var options = 1; options <= 30; options++)
        {
            var choice = new Categorical(Enumerable.Repeat(1.0, options).ToArray());
            for (var k = 1; k <= options; k++) Assert.Equal(k - 1, choice.Quantile((double)k / options));
        }
    }

    [Fact]
    public void Quantile_WhenProbabilityIsOne_IsTheLastOptionThatCanHappen()
    {
        Assert.Equal(2, new Categorical([1, 1, 1e-20]).Quantile(1));
        Assert.Equal(1, new Categorical([1, 1, 1e-20]).Quantile(Math.BitDecrement(1)));
        Assert.Equal(1, new Categorical([1, 1, 0]).Quantile(1));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheWeights()
    {
        const int Count = 100_000;
        var draws = new Categorical([2, 0, 5, 3]).Sample(new Random(1), Count);

        AssertShare(0.2, draws.Count(draw => draw == 0), Count);
        Assert.DoesNotContain(1, draws);
        AssertShare(0.5, draws.Count(draw => draw == 2), Count);
        AssertShare(0.3, draws.Count(draw => draw == 3), Count);
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_NeverPicksAnOptionWithoutWeight()
    {
        // in doubles 1 - 1/3 - 1/3 - 1/3 leaves 1e-16, so a walk that starts at 1 goes past all three
        var choice = new Categorical([0, 1, 1, 1, 0]);

        Assert.Equal(3, choice.Sample(new FixedRandom(0)));
        Assert.Equal(1, choice.Sample(new FixedRandom(FixedRandom.Largest)));
    }

    [Fact]
    public void Sample_WhenRandomIsWhereTwoOptionsMeet_NeverPicksTheOneWithoutWeightBetweenThem()
    {
        // 1 - 0.33333333333333326 is one rounding error above 2/3, where option 0 ends
        var choice = new Categorical([2, 0, 1]);

        Assert.Equal(2, choice.Sample(new FixedRandom(0.33333333333333326)));
    }

    [Fact]
    public void Probability_WhenTheWeightsChangeLater_StaysTheSame()
    {
        double[] weights = [1, 1];
        var choice = new Categorical(weights);

        weights[0] = 3;

        Assert.Equal(0.5, choice.Probability(0));
    }

    [Fact]
    public void Constructor_WhenWeightsAreInvalid_SaysWhatIsWrong()
    {
        Assert.Contains("At least one value", Refuse([]).Message);
        Assert.Contains("weights[1] is -1", Refuse([2, -1]).Message);
        Assert.Contains("weights[1] is NaN", Refuse([2, double.NaN]).Message);
        Assert.Contains("total above 0", Refuse([0, 0]).Message);
        Assert.Contains("finite total", Refuse([1e308, 1e308]).Message);

        static ArgumentException Refuse(double[] weights) =>
            Assert.Throws<ArgumentException>("weights", () => new Categorical(weights));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Categorical([1, 2]).Quantile(probability));
    }
}
