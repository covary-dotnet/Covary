using System.Globalization;
using System.Xml.Linq;

namespace Covary.Plots.Tests;

public class PlotColorTests
{
    [Fact]
    public void Line_WhenColorIsOmitted_AvoidsColorsAlreadyUsed()
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1], color: PlotColor.Rust);
        for (var i = 0; i < 4; i++) plot.Line([0, 1], [0, 1]);

        // the fourth finds every colour used once, so it starts again
        Assert.Equal(
            [PlotColor.Rust, PlotColor.Blue, PlotColor.Green, PlotColor.Ink, PlotColor.Blue],
            plot.Series.Select(s => s.Color));
    }

    [Fact]
    public void Line_WhenItHasToRepeatAColor_IsDashedInThePlotAndTheLegend()
    {
        var plot = new Plot();
        for (var i = 0; i < 5; i++) plot.Line([0, 1], [i, i], label: $"{i}");

        // the lines in the plot come first, and then those in the legend
        var dashed = new SvgFigure(plot.ToSvg()).Shapes("path")
            .Where(p => p.Attribute("stroke-width") is not null)
            .Select(p => p.Attribute("stroke-dasharray") is not null);

        Assert.Equal([false, false, false, false, true, false, false, false, false, true], dashed);
    }

    [Fact]
    public void Line_WhenItHasToRepeatAColor_DrawsAPointBetweenGapsAsARing()
    {
        var plot = new Plot();
        for (var i = 0; i < 5; i++) plot.Line([0, 1, 2], [double.NaN, i, double.NaN]);

        var ring = Assert.Single(new SvgFigure(plot.ToSvg()).Shapes("circle"));

        Assert.Equal("none", (string?)ring.Attribute("fill"));
        Assert.Equal("#2f45b8", (string?)ring.Attribute("stroke"));
    }

    [Fact]
    public void Line_WhenItsColorIsGivenOrOnlyOnPoints_IsNotDashed()
    {
        var plot = new Plot();
        for (var i = 0; i < 4; i++) plot.Scatter([0, 1], [i, i]);
        for (var i = 0; i < 4; i++) plot.Line([0, 1], [i, i]);
        plot.Line([0, 1], [5, 5], color: PlotColor.Blue);

        Assert.DoesNotContain("stroke-dasharray", plot.ToSvg());
    }

    [Fact]
    public void Series_WhenTheyHaveToRepeatAColor_LookDifferentFromTheFirst()
    {
        double[] x = [0, 1];
        Action<Plot>[] kinds =
        [
            plot => plot.Scatter(x, x, label: "a"),
            plot => plot.ErrorBars(x, x, x, label: "a"),
            plot => plot.FillBetween(x, x, x, label: "a"),
            plot => plot.Bars(x, x, label: "a"),
            plot => plot.BoxPlot(["a", "b"], [x, x], label: "a"),
        ];

        Assert.All(kinds, add =>
        {
            var plot = new Plot();
            for (var i = 0; i < 4; i++) add(plot);
            Assert.DoesNotContain(Marks(plot), IsDashedOrRing);

            // one or more in the plot, and one in the legend
            add(plot);
            Assert.True(Marks(plot).Count(IsDashedOrRing) >= 2);
        });

        static IEnumerable<XElement> Marks(Plot plot)
        {
            var figure = new SvgFigure(plot.ToSvg());

            return figure.Shapes("path").Concat(figure.Shapes("circle"));
        }

        static bool IsDashedOrRing(XElement shape) =>
            shape.Attribute("stroke-dasharray") is not null
            || (shape.Name.LocalName == "circle" && (string?)shape.Attribute("fill") == "none");
    }

    [Fact]
    public void FillBetween_WhenColorMatchesItsLine_DrawsBothInThatColor()
    {
        var plot = new Plot();
        plot.FillBetween([0, 1], [0, 0], [1, 1], color: PlotColor.Green);
        plot.Line([0, 1], [0, 1], color: PlotColor.Green);

        var strokes = new SvgFigure(plot.ToSvg()).Shapes("path").Select(p => (string?)p.Attribute("stroke"));

        Assert.Equal(2, strokes.Count(stroke => stroke == "#128066"));
    }

    [Fact]
    public void Palette_HasTheColorsOfTheBrand()
    {
        PlotColor[] palette =
            [PlotColor.Blue, PlotColor.Rust, PlotColor.Green, PlotColor.Ink, PlotColor.White, PlotColor.Apricot];

        Assert.Equal(
            ["#2f45b8", "#b04c06", "#128066", "#1b2140", "#ffffff", "#ffd0a0"],
            palette.Select(color => color.ToString()));
    }

    [Fact]
    public void FromHex_WhenGivenSixDigits_ReadsRedGreenAndBlue()
    {
        // 1f is 1 * 16 + 15 = 31, 4f is 4 * 16 + 15 = 79 and bf is 11 * 16 + 15 = 191
        Assert.Equal(new PlotColor(31, 79, 191), PlotColor.FromHex("#1f4fbf"));
        Assert.Equal(new PlotColor(31, 79, 191), PlotColor.FromHex("#1F4FBF"));
        Assert.Equal("#1f4fbf", new PlotColor(31, 79, 191).ToString());

        // a small amount still has two digits
        Assert.Equal("#00050a", new PlotColor(0, 5, 10).ToString());
    }

    [Theory]
    [InlineData("1f4fbf", "'1f4fbf' must be # and six digits")]
    [InlineData("01f4fbf", "'01f4fbf' must be # and six digits")]
    [InlineData("#1f4fb", "'#1f4fb' must be # and six digits")]
    [InlineData("#1f4fbf00", "'#1f4fbf00' must be # and six digits")]
    [InlineData("", "'' must be # and six digits")]
    [InlineData("#1f4fbg", "'#1f4fbg' has a 'g'")]
    [InlineData("#1f 4bf", "'#1f 4bf' has a ' '")]
    public void FromHex_WhenTheTextIsWrong_ThrowsSayingWhy(string hex, string message)
    {
        var error = Assert.Throws<ArgumentException>("hex", () => PlotColor.FromHex(hex));

        Assert.StartsWith(message, error.Message);
    }

    [Fact]
    public void Marks_WhenGivenAnyColor_AreDrawnInIt()
    {
        // one pale colour for each mark, because nothing is refused for being hard to see
        var plot = new Plot();
        plot.Line([0, 1], [0, 1], color: new PlotColor(250, 250, 1));
        plot.Arrow((0, 0), (1, 1), new PlotColor(250, 250, 2));
        plot.Text((0, 0), "a", new PlotColor(250, 250, 3));
        plot.Circle((0, 0), 1, fill: new PlotColor(250, 250, 4), outline: new PlotColor(250, 250, 5));
        plot.SlopeField((x, y) => 1, (0, 1), (0, 1), new PlotColor(250, 250, 6));
        plot.FillUnder(x => 1, 0, 1, fill: new PlotColor(250, 250, 7));
        plot.VectorField((x, y) => (1, 1), (0, 1), (0, 1), new PlotColor(250, 250, 8));
        plot.Scatter([0], [0], color: new PlotColor(250, 250, 9));
        plot.Bars([0], [1], color: new PlotColor(250, 250, 10));

        var svg = plot.ToSvg();

        // an arrow or a field uses its colour twice, for the lines and for the heads
        int[] uses = [1, 2, 1, 1, 1, 2, 1, 2, 1, 1];
        Assert.Equal(uses, Enumerable.Range(1, 10).Select(i => svg.Split($"\"#fafa{i:x2}\"").Length - 1));
    }

    [Fact]
    public void Marks_WhenColorIsOmitted_UseInkAndApricot()
    {
        var plot = new Plot { Axes = false };
        plot.Segment((0, 0), (1, 1));
        plot.Arrow((0, 0), (1, 1));
        plot.Text((0, 0), "a");
        plot.VectorField((x, y) => (1, 1), (0, 1), (0, 1));
        plot.SlopeField((x, y) => 1, (0, 1), (0, 1));
        plot.FillUnder(x => 1, 0, 1);

        var colors = new SvgFigure(plot.ToSvg()).Shapes("svg").Single().Elements()
            .SelectMany(shape => new[] { (string?)shape.Attribute("fill"), (string?)shape.Attribute("stroke") })
            .Where(color => color is not (null or "none"));

        // a line has one colour, and an arrow or a field has another for its head
        Assert.Equal([.. Enumerable.Repeat("#1b2140", 8), "#ffd0a0"], colors);
    }

    [Theory]
    [InlineData("#ffffff")]
    [InlineData("#fffcf6")] // the cream of the website
    public void Line_WhenColorIsPickedForIt_StandsOutFromThePage(string page)
    {
        var plot = new Plot();
        for (var i = 0; i < 4; i++) plot.Line([0, 1], [0, 1]);

        var strokes = new SvgFigure(plot.ToSvg()).Shapes("path")
            .Where(p => p.Attribute("stroke-width") is not null)
            .Select(p => (string)p.Attribute("stroke")!);

        // the web accessibility rules (WCAG) ask for 4.5 for text. Black on white is 21
        Assert.All(strokes, stroke => Assert.True(Contrast(page, stroke) >= 4.5, stroke));
    }

    [Fact]
    public void HeatMap_WhenHeightRises_DarkensByEqualSteps()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));

        // CIE lightness, from 0 for black to 100 for white, is spaced to match what the eye sees
        var lightness = new SvgFigure(plot.ToSvg()).Shapes("g").Single().Elements()
            .Select(shade => 116 * Math.Cbrt(Luminance((string)shade.Attribute("fill")!)) - 16)
            .ToArray();

        // the 32 shades go from 97 down to 45 in 31 steps of 1.7, give or take the rounding of each colour
        var steps = lightness.Zip(lightness.Skip(1), (lighter, darker) => lighter - darker);
        Assert.Equal(31, steps.Count());
        Assert.All(steps, step => Assert.InRange(step, 1.3, 2.1));
    }

    /// <summary>How many times brighter the page is. Each has 0.05 added for light reflected off the screen.</summary>
    private static double Contrast(string page, string color) => (Luminance(page) + 0.05) / (Luminance(color) + 0.05);

    /// <summary>How bright a colour such as #2f45b8 looks, from 0 for black to 1 for white.</summary>
    private static double Luminance(string hex)
    {
        // each pair of digits is red, green or blue from 0 to 255
        // the stored numbers are spaced to suit the eye, so undo that first to get an amount of light
        // the eye is most sensitive to green and least to blue
        return 0.2126 * Light(1) + 0.7152 * Light(3) + 0.0722 * Light(5);

        double Light(int start)
        {
            var stored = int.Parse(hex.AsSpan(start, 2), NumberStyles.HexNumber) / 255.0;

            return stored <= 0.04045 ? stored / 12.92 : Math.Pow((stored + 0.055) / 1.055, 2.4);
        }
    }
}
