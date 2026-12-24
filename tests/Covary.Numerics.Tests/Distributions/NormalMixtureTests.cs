using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

public class NormalMixtureTests
{
    [Fact]
    public void MeanAndVariance_WhenTwoPartsAreApart_CountTheDistanceBetweenThem()
    {
        // the mean is (0 + 3 * 4) / 4 = 3, and the parts are 3 and 1 away from it
        // so the variance is that of the parts, 1, plus (9 + 3 * 1) / 4 = 3
        var mixture = new NormalMixture([0.25, 0.75], [Normal.FromVariance(0, 1), Normal.FromVariance(4, 1)]);

        Assert.Equal(3, mixture.Mean);
        Assert.Equal(4, mixture.Variance);
    }

    [Fact]
    public void Probabilities_WhenRoundedWeightsAddUpToMoreThanOne_AreAtMostOne()
    {
        // in doubles, 0.2 + 0.4 + 0.3 + 0.1 is one step above 1
        var mixture = new NormalMixture([0.2, 0.4, 0.3, 0.1], [.. Enumerable.Repeat(Normal.Standard, 4)]);

        Assert.Equal(1, mixture.CumulativeProbability(100));
        Assert.Equal(1, mixture.ProbabilityAbove(-100));
    }

    [Fact]
    public void Quantile_WhenDoublesNearTheMeanAreFarApart_IsStillFound()
    {
        var normal = Normal.FromStandardDeviation(1, 1e-14);
        var mixture = new NormalMixture([0.5, 0.5], [normal, normal]);

        Assert.Equal(normal.Quantile(0.975), mixture.Quantile(0.975), 3e-16);
    }

    [Theory]
    [InlineData(3.3, 0)]
    [InlineData(0, 1e-150)]
    [InlineData(0, 1e100)]
    public void Quantile_WhenThePartsAreTheSame_IsThatOfOnePart(double mean, double deviation)
    {
        var normal = Normal.FromStandardDeviation(mean, deviation);
        var mixture = new NormalMixture([0.3, 0.7], [normal, normal]);

        Assert.Equal(normal.Quantile(0.3), mixture.Quantile(0.3), 1e-12 * deviation);
    }

    [Fact]
    public void Quantile_WhenOnePartIsAlwaysZero_IsThatOfTheOtherOnEachSide()
    {
        // half of the draws are 0. Below 0 there is only half of the normal, so 0.2 of all is 0.4 of it
        var mixture = new NormalMixture([0.5, 0.5], [Normal.FromVariance(0, 0), Normal.Standard]);

        Assert.Equal(Normal.Standard.Quantile(0.4), mixture.Quantile(0.2), 1e-12);
        Assert.Equal(Normal.Standard.Quantile(0.6), mixture.Quantile(0.8), 1e-12);
    }
}
