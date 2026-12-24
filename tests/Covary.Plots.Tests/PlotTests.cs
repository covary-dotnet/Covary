using System.Globalization;

namespace Covary.Plots.Tests;

public class PlotTests
{
    [Theory]
    [InlineData(60, 450, "width")]
    [InlineData(800, 100, "height")]
    [InlineData(-800, 450, "width")]
    public void ToSvg_WhenFigureIsTooSmall_ThrowsNamingTheSide(int width, int height, string side)
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1]);

        Assert.Equal(side, Assert.Throws<ArgumentException>(() => plot.ToSvg(width, height)).ParamName);
    }

    [Fact]
    public void ToSvg_WhenCallerChangesTheirArray_KeepsTheOriginalValues()
    {
        double[] y = [1, 2];
        var plot = new Plot();
        plot.Line([0, 1], y);
        var before = plot.ToSvg();

        y[0] = 100;

        Assert.Equal(before, plot.ToSvg());
    }

    [Fact]
    public void ToSvg_WhenCultureUsesDecimalCommas_WritesTheSameText()
    {
        // an ordinary axis, one with labels such as 1.25E-9, a log axis from 0.01, and a map with its own scale
        var (plain, tiny, log, map) = (new Plot(), new Plot(), new Plot { LogY = true }, new Plot());
        plain.Line([0, 1, 2], [0.1, 0.25, 0.15]);
        tiny.Line([0, 1], [1.2e-9, 1.4e-9]);
        log.Line([0, 1], [0.01, 1]);
        map.HeatMap((x, y) => x, (0, 1), (0, 1));
        var figure = new Figure([plain, tiny], [log, map]);
        var expected = figure.ToSvg();
        var original = CultureInfo.CurrentCulture;

        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            Assert.Equal(expected, figure.ToSvg());
        }
        finally
        {
            CultureInfo.CurrentCulture = original;
        }
    }

    [Fact]
    public void Save_WhenTheFileIsThere_ReplacesItWithTheSvg()
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1]);
        var figure = new Figure([plot], [plot]);
        var folder = Directory.CreateTempSubdirectory();

        try
        {
            var path = Path.Combine(folder.FullName, "plot.svg");
            figure.Save(path);
            Assert.Equal(figure.ToSvg(), File.ReadAllText(path));

            plot.Save(path, width: 400, height: 300);
            Assert.Equal(plot.ToSvg(400, 300), File.ReadAllText(path));

            // a plot that cannot be drawn leaves the file as it was
            Assert.Throws<InvalidOperationException>(() => new Plot().Save(path));
            Assert.Equal(plot.ToSvg(400, 300), File.ReadAllText(path));
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    [Fact]
    public void Save_WhenThePathIsForAnotherFormat_ThrowsBeforeWriting()
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1]);

        var error = Assert.Throws<ArgumentException>(() => plot.Save("plot.png"));

        Assert.Equal("path", error.ParamName);
        Assert.False(File.Exists("plot.png"));
    }

    [Fact]
    public void ToSvg_WhenPlotIsEmpty_Throws()
    {
        Assert.Throws<InvalidOperationException>(() => new Plot().ToSvg());
    }
}
