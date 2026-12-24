using Covary.Plots.Marks;

namespace Covary.Plots.Tests;

public class PlotFunctionTests
{
    [Fact]
    public void Function_WhenAdded_SamplesEvenlyFromStartToStop()
    {
        var plot = new Plot();
        plot.Function(x => x * x, from: -1, to: 1, samples: 5);

        var series = Assert.Single(plot.Series);
        Assert.Equal([-1, -0.5, 0, 0.5, 1], series.X);
        Assert.Equal([1, 0.25, 0, 0.25, 1], series.Upper);
    }

    [Fact]
    public void FillUnder_WhenTheFunctionChangesSign_FillsBetweenItAndZero()
    {
        var plot = new Plot();
        plot.FillUnder(x => x, from: -2, to: 1);

        // two triangles that meet at (0, 0): from (-2, -2) up to the axis, and from there up to (1, 1)
        var corners = Assert.IsType<Polygon>(Assert.Single(plot.Marks)).Points;
        Assert.Equal([(-2, 0), (-2, -2)], corners[..2]);
        Assert.Equal([(1, 1), (1, 0)], corners[^2..]);
        Assert.All(corners[1..^1], corner => Assert.Equal(corner.X, corner.Y));
    }

    [Fact]
    public void FillUnder_WhenGivenMoreSamples_FindsANarrowPeak()
    {
        // a triangle 0.002 wide and 1000 high, between two of the 257 samples, which are 1 / 128 apart
        var plot = new Plot();
        plot.FillUnder(x => Math.Max(0, 1000 - 1e6 * Math.Abs(x - 0.004)), -1, 1, samples: 2001);

        // they are now 0.001 apart, so one is at the top
        var corners = Assert.IsType<Polygon>(Assert.Single(plot.Marks)).Points;
        Assert.Equal(1000, corners.Max(corner => corner.Y), tolerance: 1e-6);
    }

    [Fact]
    public void FillUnder_WhenAddedBeforeItsCurve_LeavesTheFirstColorForTheCurve()
    {
        var plot = new Plot();
        plot.FillUnder(x => x, 0, 1);
        plot.Function(x => x, 0, 1);

        Assert.Equal(PlotColor.Blue, Assert.Single(plot.Series).Color);
    }

    [Fact]
    public void Function_WhenDrawnTwice_IsNotEvaluatedAgain()
    {
        var calls = 0;
        var plot = new Plot();
        plot.Function(_ => ++calls, 0, 1, samples: 10);

        plot.ToSvg();
        plot.ToSvg();

        Assert.Equal(10, calls);
    }

    [Fact]
    public void Function_WhenResultCannotBeDrawn_ThrowsNamingTheX()
    {
        var plot = new Plot();

        // 1 / 0 is infinite, and exp(700) is about 1e304
        var infinite = Assert.Throws<ArgumentException>(() => plot.Function(x => 1 / x, -1, 1, samples: 3));
        var tooLarge = Assert.Throws<ArgumentException>(() => plot.Function(Math.Exp, 0, 700, samples: 2));

        Assert.StartsWith("f(0)", infinite.Message);
        Assert.StartsWith("f(700)", tooLarge.Message);
        Assert.Empty(plot.Series);
    }

    [Theory]
    [InlineData(1, 1, 257, "to")]
    [InlineData(0, double.NaN, 257, "to")]
    [InlineData(double.NegativeInfinity, 1, 257, "from")]
    [InlineData(0, 1, 1, "samples")]
    public void Function_WhenSamplesCannotBePlaced_ThrowsNamingTheArgument(
        double from,
        double to,
        int samples,
        string name)
    {
        var exception = Assert.ThrowsAny<ArgumentException>(() => new Plot().Function(x => x, from, to, samples));

        Assert.Equal(name, exception.ParamName);
    }
}
