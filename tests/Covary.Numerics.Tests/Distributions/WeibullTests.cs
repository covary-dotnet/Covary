using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class WeibullTests
{
    [Fact]
    public void Members_WhenShapeIsTwo_MatchHandWorkedValues()
    {
        // parts that last about 10 years. At 5 years (x / scale)^shape is 1/4, and 1 - exp(-1/4) = 22% have failed
        var life = new Weibull(shape: 2, scale: 10);

        Assert.Equal(1 - Math.Exp(-0.25), life.CumulativeProbability(5), 1e-15);
        Assert.Equal(Math.Exp(-0.25), life.ProbabilityAbove(5), 1e-15);

        // density = 2 / 10 * (5 / 10) * exp(-1/4)
        Assert.Equal(0.1 * Math.Exp(-0.25), life.Density(5), 1e-15);

        // gamma(1.5) = root(pi) / 2 and gamma(2) = 1
        Assert.Equal(5 * Math.Sqrt(Math.PI), life.Mean, 1e-13);
        Assert.Equal(100 - 25 * Math.PI, life.Variance, 1e-12);
        Assert.Equal(Math.Sqrt(100 - 25 * Math.PI), life.StandardDeviation, 1e-13);

        // solve (x / 10)^2 = -log(0.9)
        Assert.Equal(10 * Math.Sqrt(-Math.Log(0.9)), life.Quantile(0.1), 1e-14);
    }

    [Theory]
    [InlineData(new[] { 1.0, 2, 3, 4, 5 }, 2.2938066707123167, 3.3942907181094866, 1e-13)]
    [InlineData(new[] { 1e100, 2e100, 3e100 }, 2.7385731735959605, 2.2585862462440261e100, 1e-12)]
    [InlineData(new[] { 1e-300, 1 }, 0.0034734254234742010, 1.5758163989688428e-76, 1e-12)]
    [InlineData(new[] { 999.0, 1000, 1001, 1003 }, 687.34444462833084, 1001.5156719340160, 1e-11)]
    public void Fit_WhenGivenAFewValues_SolvesTheEquationForTheShape(
        double[] values, double shape, double scale, double accuracy)
    {
        // expected values are from solving the equation to 50 digits in Python's mpmath
        var fitted = Weibull.Fit(values);

        Assert.Equal(shape, fitted.Shape, accuracy * shape);
        Assert.Equal(scale, fitted.Scale, accuracy * scale);
    }

    [Theory]
    [InlineData(40, 1, 17.806073758033325)]
    [InlineData(50, 3, 42.359760799209406)] // rounding moves the lowest shape past the root
    public void Fit_WhenOneValueIsFarBelowManyEqualOnes_FindsTheShape(int count, double low, double shape)
    {
        // the root is then hardly above the lowest shape it can be. From mpmath as well
        var fitted = Weibull.Fit([.. Enumerable.Repeat(10.0, count), low]);

        Assert.Equal(shape, fitted.Shape, 1e-12 * shape);
    }

    [Fact]
    public void Fit_WhenAValueIsZero_SaysWhichOne()
    {
        var zero = Assert.Throws<ArgumentException>("values", () => Weibull.Fit([1, 0]));

        Assert.StartsWith("values[1] is 0", zero.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-12)]
    [InlineData(0.4)]
    [InlineData(20)]
    public void Members_WhenShapeIsOne_MatchTheExponential(double x)
    {
        var weibull = new Weibull(shape: 1, scale: 0.5);
        var exponential = new Exponential(2);

        Assert.Equal(exponential.Density(x), weibull.Density(x), 1e-14 * exponential.Density(x));
        Assert.Equal(exponential.CumulativeProbability(x), weibull.CumulativeProbability(x));
        Assert.Equal(exponential.ProbabilityAbove(x), weibull.ProbabilityAbove(x));
        Assert.Equal(exponential.Mean, weibull.Mean, 1e-14);
        Assert.Equal(exponential.Variance, weibull.Variance, 1e-14);
    }

    [Theory]
    [InlineData(0.5, 6, 180)]
    [InlineData(1.5, 2.70823587885280083, 3.38121256332538802)]
    [InlineData(20, 2.92051279668832693, 0.0327619331815858247)]
    [InlineData(99, 2.98280858214847191, 0.00147165979029735874)]
    [InlineData(101, 2.98314323621027675, 0.00141467266940709293)]
    [InlineData(1000, 2.9982713174537864, 1.47657841333649197e-5)]
    [InlineData(1e6, 2.99999826835597246, 1.48043678740444658e-11)]
    public void MeanAndVariance_WhenComparedWithHighPrecisionValues_Agree(double shape, double mean, double variance)
    {
        // from mpmath, to 40 digits. For a large shape every value is close to the scale, and gamma(1 + 2 / shape) and
        // gamma(1 + 1 / shape)^2 share most of their digits
        var weibull = new Weibull(shape, scale: 3);

        Assert.Equal(mean, weibull.Mean, 1e-14 * mean);
        Assert.Equal(variance, weibull.Variance, 3e-11 * variance);
    }

    [Theory]
    [InlineData(1e6, 3, 3.000007, 0.99996677574675982, 3.3224253240178681e-5, 4.7379961176523142)]
    [InlineData(1e6, 3, 2.99999, 0.035044984853020942, 0.96495501514697906, 9.3478889185542498)]
    [InlineData(1e6, 3e-6, 3.000007e-6, 0.9999667757467474, 3.3224253252604183e-5, 18.553506675954311)]
    [InlineData(1e6, 3e6, 3000007, 0.99996677574674951, 3.3224253250487675e-5, -9.0775144400317637)]
    [InlineData(1e10, 3, 3.0000000005, 0.99498083041284843, 0.0050191695871515657, 18.299414665685891)]
    [InlineData(1000, 3, 2.8, 1.0883701509771614e-30, 1, -63.114735625150536)]
    [InlineData(5, 3, 1.4999, 0.030756670637627223, 0.96924332936237278, -2.2932693587518708)]
    [InlineData(5, 3, 1.5001, 0.030776862996830619, 0.96922313700316938, -2.2927568587512659)]
    [InlineData(5, 3, 4.4999, 0.99949598588659595, 0.000504014113404047, -5.4603091211770781)]
    [InlineData(5, 3, 4.5001, 0.99949683569318719, 0.00050316430681281476, -5.4618188434009342)]
    public void Probabilities_WhenTheShapeIsLarge_MatchHighPrecisionValues(
        double shape, double scale, double x, double below, double above, double logDensity)
    {
        // from mpmath with 60 digits, for the doubles as they are. The last four are on both sides of the two places
        // where the formula changes, half a scale from the scale
        var weibull = new Weibull(shape, scale);

        Assert.Equal(below, weibull.CumulativeProbability(x), 1e-13 * below);
        Assert.Equal(above, weibull.ProbabilityAbove(x), 1e-13 * above);
        Assert.Equal(logDensity, weibull.LogDensity(x), 1e-13 * Math.Abs(logDensity));
    }

    [Theory]
    [InlineData(0.5, double.PositiveInfinity)]
    [InlineData(1, 0.25)] // 1 / scale
    [InlineData(1.5, 0)]
    public void Density_WhenXIsZero_DependsOnTheShape(double shape, double expected)
    {
        Assert.Equal(expected, new Weibull(shape, scale: 4).Density(0), 1e-15);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var weibull = new Weibull(shape: 2, scale: 10);

        Assert.Equal(0, weibull.Density(-1));
        Assert.Equal(double.NegativeInfinity, weibull.LogDensity(-1));
        Assert.Equal(0, weibull.CumulativeProbability(-1));
        Assert.Equal(1, weibull.ProbabilityAbove(-1));
        Assert.Equal(0, weibull.Quantile(0));
        Assert.Equal(0, weibull.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, weibull.Density(double.NaN));
        Assert.Equal(double.NaN, weibull.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(2)]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability(double shape)
    {
        const int Count = 100_000;
        var weibull = new Weibull(shape, scale: 10);

        var draws = weibull.Sample(new Random(1), Count);

        AssertMean(weibull.Mean, draws.Mean(), weibull.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = weibull.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => new Weibull(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new Weibull(1, setting));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Weibull(2, 10).Quantile(probability));
    }
}
