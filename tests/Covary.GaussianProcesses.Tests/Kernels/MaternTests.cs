using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public abstract class MaternTests
{
    protected abstract Kernel Create(double lengthScale, double variance);

    [Fact]
    public void Covariance_WhenPointsAreTheSame_ReturnsVariance()
    {
        var kernel = Create(lengthScale: 2, variance: 4);

        Assert.Equal(4, kernel.Covariance(3, 3), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreSwapped_ReturnsSameValue()
    {
        var kernel = Create(lengthScale: 1.5, variance: 3);

        Assert.Equal(kernel.Covariance(-1, 2), kernel.Covariance(2, -1), precision: 12);
    }

    [Fact]
    public void Covariance_WhenLengthScaleAndDistanceDouble_ReturnsSameValue()
    {
        var narrow = Create(lengthScale: 1, variance: 2);
        var wide = Create(lengthScale: 2, variance: 2);

        Assert.Equal(narrow.Covariance(0, 1), wide.Covariance(0, 2), precision: 12);
    }

    [Fact]
    public void Gradient_WhenPointsAreTheSame_ReturnsZeroAndVariance()
    {
        var kernel = Create(lengthScale: 2, variance: 4);

        Assert.Equal([0, 4], kernel.Gradient(3, 3).AsSpan().ToArray());
    }

    [Theory]
    [InlineData(double.Epsilon, 1)] // the distance is infinite
    [InlineData(1, 1.1e154)] // its square is 1.2e308, and 3 or 5 times that is infinite
    public void Covariance_WhenScaledDistanceOverflows_ReturnsZeroWithZeroGradient(double lengthScale, double x)
    {
        var kernel = Create(lengthScale, variance: 2);

        Assert.Equal(0, kernel.Covariance(0, x));
        Assert.Equal([0, 0], kernel.Gradient(0, x).AsSpan().ToArray());
    }

    [Theory]
    [InlineData(0, 0.5)]
    [InlineData(3, 1)]
    [InlineData(-2, 2)]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(double x1, double x2)
    {
        var kernel = Create(lengthScale: 1.7, variance: 2.5);

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(x1, x2),
            kernel.LogSettings,
            kernel.Gradient(x1, x2));
    }

    [Fact]
    public void LogSettings_WhenGivenSettings_ReturnsTheirLogsInConstructorOrder()
    {
        var kernel = Create(lengthScale: 2, variance: 3);

        Assert.Equal(2, kernel.SettingCount);
        Assert.Equal([Math.Log(2), Math.Log(3)], kernel.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewLogSettings_ReturnsNewKernelAndLeavesOriginalUnchanged()
    {
        var kernel = Create(lengthScale: 1, variance: 1);

        var updated = kernel.WithLogSettings(Vector<double>.From([Math.Log(2), Math.Log(3)]));

        Assert.IsType(kernel.GetType(), updated);
        Assert.Equal(Math.Log(2), updated.LogSettings[0], precision: 12);
        Assert.Equal(Math.Log(3), updated.LogSettings[1], precision: 12);
        Assert.Equal([0, 0], kernel.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void WithLogSettings_WhenGivenItsOwnLogSettings_ReturnsKernelWithSameCovariance()
    {
        var kernel = Create(lengthScale: 1.3, variance: 0.4);

        var rebuilt = kernel.WithLogSettings(kernel.LogSettings);

        Assert.Equal(kernel.Covariance(-1, 2.5), rebuilt.Covariance(-1, 2.5), precision: 12);
    }
}
