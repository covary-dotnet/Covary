using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

/// <summary>The kernels that take a length scale for each input.</summary>
public class LengthScalesTests
{
    public static TheoryData<Func<double[], Kernel>> Create =>
    [
        new(scales => new Rbf(scales, 1.5)),
        new(scales => new Matern12(scales, 1.5)),
        new(scales => new Matern32(scales, 1.5)),
        new(scales => new Matern52(scales, 1.5)),
        new(scales => new RationalQuadratic(scales, 0.7, 1.5))
    ];

    [Theory]
    [MemberData(nameof(Create))]
    public void Covariance_WhenPointsAreThreeAndFourLengthScalesApart_IsThatOfFive(Func<double[], Kernel> create)
    {
        // 6 / 2 = 3 and 40 / 10 = 4, and by Pythagoras that is a distance of 5 length scales
        var several = create([2, 10]);
        var one = create([1]);

        Assert.Equal(one.Covariance(0, 5), several.Covariance([1, 50], [7, 10]), precision: 14);
        Assert.Equal(1.5, several.Covariance([1, 50], [1, 50]));

        // each length scale gets its share of the squared distance, 9 / 25 and 16 / 25
        var gradient = several.Gradient([1, 50], [7, 10]);
        Assert.Equal(one.Gradient(0, 5)[0] * 9 / 25, gradient[0], precision: 14);
        Assert.Equal(one.Gradient(0, 5)[0] * 16 / 25, gradient[1], precision: 14);
    }

    [Theory]
    [MemberData(nameof(Create))]
    public void WithLogSettings_WhenGivenItsOwn_ReturnsTheSameKernel(Func<double[], Kernel> create)
    {
        var kernel = create([2, 10, 0.3]);

        var rebuilt = kernel.WithLogSettings(kernel.LogSettings);

        Assert.Equal(3, rebuilt.InputCount);
        Assert.Equal(kernel.SettingCount, rebuilt.LogSettings.Length);
        Assert.Equal(0, (kernel.LogSettings - rebuilt.LogSettings).Norm, precision: 12);
    }

    [Theory]
    [MemberData(nameof(Create))]
    public void Fit_WhenThereIsOneLengthScaleForTwoInputs_ShowsTheList(Func<double[], Kernel> create)
    {
        var model = new GaussianProcess(create([1]), 0.1);

        var error = Assert.Throws<ArgumentException>(() => model.Fit(Matrix<double>.From([[6, 1000]]), [1]));

        Assert.Contains("is 1, but the points have 2", error.Message);
        Assert.Contains("a length scale for each input, as in new Rbf([6, 1000], 50), or", error.Message);
    }

    [Fact]
    public void Covariance_WhenGivenWorkedExample_ReturnsExpectedValue()
    {
        var kernel = new Rbf([2, 10], variance: 3);

        // z = [(5 - 1) / 2, (30 - 20) / 10] = [2, 1], so k = 3 * exp(-(4 + 1) / 2)
        Assert.Equal(3 * Math.Exp(-2.5), kernel.Covariance([5, 30], [1, 20]), precision: 12);
    }

    [Fact]
    public void Covariance_WhenInputsAreIndependent_MatchesProductOfOneInputRbfs()
    {
        var kernel = new Rbf([0.5, 3], variance: 2);
        var product = new Rbf(0.5, 2).On(0) * new Rbf(3, 1).On(1);

        // exp(a) * exp(b) = exp(a + b)
        Assert.Equal(product.Covariance([1, 2], [1.4, -1]), kernel.Covariance([1, 2], [1.4, -1]), precision: 12);
    }

    [Fact]
    public void WriteGradient_WhenGivenWorkedExample_ReturnsLengthScalesThenVariance()
    {
        var gradient = new double[3];

        new Rbf([2, 10], variance: 3).WriteGradient([5, 30], [1, 20], gradient);

        // z = [2, 1], and the derivative for log l_i is z_i^2 * k
        var k = 3 * Math.Exp(-2.5);
        Assert.Equal(4 * k, gradient[0], precision: 12);
        Assert.Equal(k, gradient[1], precision: 12);
        Assert.Equal(k, gradient[2], precision: 12);
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewSettings_ReturnsKernelWithThoseSettings()
    {
        var logSettings = Vector<double>.From([Math.Log(2), Math.Log(3), Math.Log(4)]);

        var kernel = Assert.IsType<Rbf>(new Rbf([1, 1], 1).WithLogSettings(logSettings));

        Assert.Equal(2, kernel.LengthScales[0], precision: 12);
        Assert.Equal(3, kernel.LengthScales[1], precision: 12);
        Assert.Equal(4, kernel.Variance, precision: 12);
        Assert.Equal(0, (kernel.LogSettings - logSettings).Norm, precision: 12);
    }

    [Fact]
    public void LengthScales_WhenAnArrayChangesLater_StayAsTheyWere()
    {
        double[] lengthScales = [1, 2];
        var kernel = new Rbf(lengthScales, 1);

        lengthScales[1] = -5;
        kernel.LengthScales[0] = -5;

        Assert.Equal([1, 2], kernel.LengthScales.ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    public void Constructor_WhenSettingIsNotPositive_ThrowsNamingIt(double bad)
    {
        Assert.Throws<ArgumentOutOfRangeException>("lengthScales[1]", () => new Rbf([1, bad], 1));
        Assert.Throws<ArgumentOutOfRangeException>("variance", () => new Rbf([1, 1], bad));
    }

    [Fact]
    public void Constructor_WhenThereAreNoLengthScales_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("lengthScales", () => new Rbf([], 1));
    }

    [Fact]
    public void Covariance_WhenInputCountIsWrong_ThrowsArgumentException()
    {
        var kernel = new Rbf([1, 1], 1);

        Assert.Throws<ArgumentException>(() => kernel.Covariance(1, 2));
        Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2, 3], [1, 2, 3]));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([1], [2], new double[3]));
    }
}
