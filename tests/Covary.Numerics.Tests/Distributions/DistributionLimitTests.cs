using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// The largest and smallest settings that a distribution takes, and where it stops giving probabilities. Just inside a
/// limit the answer is compared with one that is known, and just outside it there has to be an error.
/// </summary>
public class DistributionLimitTests
{
    [Fact]
    public void Constructor_WhenASettingIsTheLastOneAllowed_TakesItAndNotTheNext()
    {
        // the smallest double above 0, and the largest one
        const double Tiny = double.Epsilon;
        const double Huge = double.MaxValue;
        const double Infinite = double.PositiveInfinity;

        AssertLimit(rate => new Exponential(rate), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(shape => new Gamma(shape, 1), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(rate => new Gamma(1, rate), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(degrees => new ChiSquared(degrees), [1e-300, Huge], [0, -Tiny, Infinite]);
        AssertLimit(a => new Beta(a, 1), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(b => new Beta(1, b), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(degrees => new FisherF(degrees, 1), [1e-300, Huge], [0, -Tiny, Infinite]);
        AssertLimit(degrees => new FisherF(1, degrees), [1e-300, Huge], [0, -Tiny, Infinite]);
        AssertLimit(shape => new Weibull(shape, 1), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new Weibull(1, scale), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(shape => new Pareto(shape, 1), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(min => new Pareto(1, min), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(mean => new InverseGaussian(mean, 1), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(shape => new InverseGaussian(1, shape), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new Laplace(0, scale), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new Logistic(0, scale), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new Cauchy(0, scale), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new GeneralizedExtremeValue(0, scale, 0), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(scale => new GeneralizedPareto(0, scale, 0), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(variance => Normal.FromVariance(0, variance), [0, Tiny, Huge], [-Tiny, Infinite]);
        AssertLimit(degrees => new StudentT(degrees), [1, Huge], [Math.BitDecrement(1.0), Infinite]);
        AssertLimit(max => new Uniform(0, max), [0, Tiny, Huge], [-Tiny, Infinite]);
        AssertLimit(max => new Triangular(0, 0, max), [Tiny, Huge], [0, -Tiny, Infinite]);
        AssertLimit(mode => new Triangular(0, mode, 1), [0, 1], [-Tiny, Math.BitIncrement(1.0)]);
        AssertLimit(p => new Bernoulli(p), [0, Tiny, 1], [-Tiny, Math.BitIncrement(1.0)]);
        AssertLimit(p => new Binomial(3, p), [0, Tiny, 1], [-Tiny, Math.BitIncrement(1.0)]);

        // these keep every likely count small enough for an int
        AssertLimit(Geometric.CountingTrials, [2e-8, 1], [Math.BitDecrement(2e-8), Math.BitIncrement(1.0)]);
        AssertLimit(mean => new Poisson(mean), [0, 1e9], [-Tiny, Math.BitIncrement(1e9)]);
        AssertLimit(r => NegativeBinomial.CountingFailures(r, 0.5), [Tiny, 1e6], [0, Math.BitIncrement(1e6)]);
        AssertLimit(p => NegativeBinomial.CountingFailures(0.01, p), [2e-8, 1], [Math.BitDecrement(2e-8)]);

        // a Wishart with p rows needs more than p - 1 degrees of freedom
        var scale = Matrix<double>.Identity(3);
        AssertLimit(degrees => new Wishart(degrees, scale), [Math.BitIncrement(2.0)], [2, Infinite]);
        AssertLimit(degrees => new InverseWishart(degrees, scale), [Math.BitIncrement(2.0)], [2, Infinite]);
    }

    [Fact]
    public void Counts_WhenTheMeanIsAtItsLimit_AreRightAndFitInAnInt()
    {
        // from mpmath
        AssertClose(0.50000841044173899, new Poisson(1e9).CumulativeProbability(1_000_000_000), 1e-12);
        AssertClose(
            0.50028209475651203, NegativeBinomial.CountingFailures(1e6, 0.5).CumulativeProbability(1_000_000), 1e-12);
        AssertClose(
            0.065187061812478238, NegativeBinomial.CountingFailures(0.019999, 2e-8).ProbabilityAbove(1_000_000), 1e-12);

        // half of the waits are over after log(1/2) / log(1 - 2e-8) = 34,657,358.7 trials
        var rare = Geometric.CountingTrials(2e-8);
        Assert.Equal(34_657_359, rare.Quantile(0.5));

        // the last double below 1 leaves 1.1e-16 above it, which comes after 1,836,840,010 trials
        // the quantile is about 1% below that, because cumulative probabilities this close to 1 are rounded
        Assert.InRange(rare.Quantile(Math.BitDecrement(1.0)), 1_800_000_000, 1_836_840_011);
    }

    [Fact]
    public void PoissonSample_WhenTheMeanIsAMillion_IsTheLargestItDraws()
    {
        // the standard deviation is 1000
        Assert.InRange(new Poisson(1e6).Sample(new Random(1)), 995_000, 1_005_000);

        AssertRefused(
            "so it must be at most 1000000", () => new Poisson(Math.BitIncrement(1e6)).Sample(new Random(1)));
    }

    [Fact]
    public void Density_WhenThereIsNoWidth_IsRefused()
    {
        // the smallest double is still a width
        var narrowest = Normal.FromVariance(0, double.Epsilon);
        Assert.Equal(-0.5 * (Math.Log(2 * Math.PI) + Math.Log(double.Epsilon)), narrowest.LogDensity(0), 1e-12);
        Assert.Equal(1 / 1e-300, new Uniform(0, 1e-300).Density(1e-301), 1e286);

        AssertRefused("variance of 0 has no density", () => Normal.FromVariance(0, 0).LogDensity(0));
        AssertRefused("variance of 0 has no density", () => Normal.FromVariance(0, 0).Density(0));
        AssertRefused("variance of 0 has no density", () => new LogNormal(Normal.FromVariance(0, 0)).Density(1));
        AssertRefused("no width has no density", () => new Uniform(3, 3).Density(3));
    }

    [Fact]
    public void BetaAndFisherF_WhenBothSettingsAreLarge_HaveTheirLimitAtAMillionAndTenToTheTwentieth()
    {
        // from mpmath. x is within 3 standard deviations of the mean, and a double of this size leaves 5 to 9 digits
        AssertClose(0.4997340385177053, new Beta(1_000_001, 1e20).CumulativeProbability(1e-14), 1e-9);
        AssertClose(0.50013298076090415, new Beta(1e6, 1e22).CumulativeProbability(1e-16), 1e-9);
        AssertClose(0.022804095898761154, new Beta(1e6, 1e22).ProbabilityAbove(1.002e-16), 1e-9);
        AssertClose(0.049844700970952302, new Beta(1e20, 1e20).ProbabilityAbove(0.5 + Math.ScaleB(1, -34)), 1e-5);
        AssertClose(0.15865521363168755, new FisherF(2e6, 2e20).ProbabilityAbove(1.001), 1e-9);

        const string Reason = "With both above a million, neither can be above 1e20";
        var next = Math.BitIncrement(1e20);
        AssertRefused(Reason, () => new Beta(1_000_001, next).CumulativeProbability(1e-14));
        AssertRefused(Reason, () => new Beta(next, 1_000_001).ProbabilityAbove(0.5));
        AssertRefused(Reason, () => new Beta(1_000_001, next).Quantile(0.5));
        AssertRefused(Reason, () => new FisherF(2_000_002, 2 * next).CumulativeProbability(1));
        AssertRefused(Reason, () => new FisherF(2_000_002, 2 * next).Quantile(0.5));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(0.5)]
    [InlineData(1 - 1e-3)]
    public void Quantile_WhenWholeNumbers_AllowsATrillionthForRounding(double below)
    {
        // the cumulative probability of 0. The room for rounding is 1e-12 of the smaller side
        var trial = new Bernoulli(1 - below);
        below = trial.CumulativeProbability(0);
        var room = 1e-12 * Math.Min(below, 1 - below);

        Assert.Equal(0, trial.Quantile(below + 0.8 * room));
        Assert.Equal(1, trial.Quantile(below + 1.2 * room));

        // the same through each of the two searches
        Assert.Equal(0, new Binomial(1, 1 - below).Quantile(below + 0.8 * room));
        Assert.Equal(1, new Binomial(1, 1 - below).Quantile(below + 1.2 * room));
        Assert.Equal(0, new Categorical([below, 1 - below]).Quantile(below + 0.8 * room));
        Assert.Equal(1, new Categorical([below, 1 - below]).Quantile(below + 1.2 * room));
    }

    [Fact]
    public void Quantile_WhenItIsBelowTheSmallestThatIsSearched_IsZero()
    {
        // for a shape of 1/2 and a rate of 1, the probability of x or less is close to 2 * root(x / pi) near 0
        // the search ends at 1e-307, where a double begins to lose digits, and the rate divides after that
        AssertClose(1.2566370614359172e-307, new Gamma(0.5, 1).Quantile(4e-154), 1e-12);
        AssertClose(1.2566370614359172e-301, new Gamma(0.5, 1e-6).Quantile(4e-154), 1e-12);
        Assert.Equal(0, new Gamma(0.5, 1).Quantile(3e-154));
        Assert.Equal(0, new Gamma(0.5, 1e-6).Quantile(3e-154));

        // a Beta(1/2, 1) has root(x) below x
        AssertClose(1.6e-307, new Beta(0.5, 1).Quantile(4e-154), 1e-12);
        Assert.Equal(0, new Beta(0.5, 1).Quantile(3e-154));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void MultivariateNormal_WhenTwoValuesAreAlmostEqual_HasADensityDownToATrillionth(double unit)
    {
        // two values with a deviation of one unit and a correlation r. Knowing one leaves 1 - r^2 of the other
        Matrix<double> Covariance(double r) =>
            Matrix<double>.From([[unit * unit, r * unit * unit], [r * unit * unit, unit * unit]]);

        // at the mean the density is 1 / (2 * pi * root(determinant)). Rounding r by 1e-16 is a share of 1e-4 here
        const double Left = 1.2e-12;
        var close = new MultivariateNormal([0, 0], Covariance(1 - Left / 2));
        Assert.Equal(-Math.Log(2 * Math.PI * unit * unit * Math.Sqrt(Left)), close.LogDensity([0, 0]), 3e-4);

        var closer = new MultivariateNormal([0, 0], Covariance(1 - 0.8e-12 / 2));
        AssertRefused("The covariance is singular", () => closer.LogDensity([0, 0]));

        // above 1 there is no such correlation, but up to 1e-11 of the variance counts as rounding
        var draw = new MultivariateNormal([0, 0], Covariance(1 + 0.8e-11 / 2)).Sample(new Random(1));
        Assert.Equal(1, draw[0] / draw[1], 1e-9);
        AssertRefused(
            "Matrix is not a covariance", () => new MultivariateNormal([0, 0], Covariance(1 + 1.2e-11 / 2)));
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Wishart_WhenTheScaleIsAlmostSingular_IsRefusedIfRoundingIsATenthOfIt(double unit)
    {
        // rounding is 2.2e-16 times the condition number, which is 4 / left for a correlation of 1 - left / 2
        Matrix<double> Scale(double left) =>
            Matrix<double>.From([[unit, (1 - left / 2) * unit], [(1 - left / 2) * unit, unit]]);

        // with 3 degrees of freedom and 2 rows, the density at the scale itself is
        // exp(-1) / (2^3 * det(scale)^(3 / 2) * pi / 2). For a difference of 2^-46 rounding costs about 1 digit
        var left = Math.ScaleB(1, -46);
        var scale = Scale(left);
        var expected = -1 - Math.Log(4 * Math.PI) - 1.5 * Math.Log(unit * unit * left);
        Assert.Equal(expected, new Wishart(3, scale).LogDensity(scale), 0.2);

        AssertRefused("not positive definite", () => new Wishart(3, Scale(Math.ScaleB(1, -50))));
        AssertRefused("not positive definite", () => new InverseWishart(3, Scale(Math.ScaleB(1, -50))));
    }

    [Fact]
    public void DirichletLogDensity_WhenTheSharesDoNotQuiteAddUp_AllowsAHundredMillionth()
    {
        // with all parameters at 1 the density is 2 everywhere, for three shares
        var flat = new Dirichlet([1, 1, 1]);

        foreach (var off in new[] { 0.9e-8, -0.9e-8 })
            Assert.Equal(Math.Log(2), flat.LogDensity([0.2, 0.3, 0.5 + off]), 1e-7);

        foreach (var off in new[] { 1.1e-8, -1.1e-8 })
        {
            var error = Assert.Throws<ArgumentException>("shares", () => flat.LogDensity([0.2, 0.3, 0.5 + off]));
            Assert.Contains("shares must add up to 1", error.Message);
        }
    }

    private static void AssertLimit(Func<double, object> create, double[] allowed, double[] refused)
    {
        Assert.All(allowed, setting => Assert.NotNull(create(setting)));
        Assert.All(refused, setting => Assert.Throws<ArgumentOutOfRangeException>(() => create(setting)));
    }

    private static void AssertClose(double expected, double actual, double accuracy) =>
        Assert.Equal(1, actual / expected, accuracy);

    private static void AssertRefused(string reason, Func<object> calculation) =>
        Assert.Contains(reason, Assert.Throws<CalculationException>(calculation).Message);
}
