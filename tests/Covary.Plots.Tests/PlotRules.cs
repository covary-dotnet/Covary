using System.Text.RegularExpressions;
using System.Xml.Linq;
using Covary.Tests;
using QuickCheck;

namespace Covary.Plots.Tests;

public class PlotRules
{
    /// <summary>What to add to a plot, for points that are fine or with one that is not.</summary>
    public enum Mark { Line, Scatter, FillBetween, ErrorBars, Bars, Histogram, BoxPlot, Lines, Shapes }

    // what XML has a meaning for, and at the end three characters that it cannot hold: a control code, a
    // noncharacter and half of a pair
    private static Generator<string> Text { get; } = Generate.String(
        Generate.Elements('<', '&', '>', '"', '\'', ']', ' ', 'a', '\n', '\u00E9', '\u0001', '\uFFFF', '\uD800'), 0, 8);

    [Fact]
    public void Scatter_ForAnyPoints_PutsEachDotAtItsValue() =>
        Property.ForAll(HardPoints.Draw, points =>
        {
            CoverHardAxes(points);
            var plot = points.NewPlot();
            plot.Scatter(points.X, points.Y);

            var figure = new SvgFigure(plot.ToSvg());

            var places = points.Heights.Index().Where(point => point.Item is not null).ToArray();
            var dots = figure.Shapes("circle").ToArray();
            Assert.Equal(places.Length, dots.Length);

            // equal steps are equally long, on a log axis too. y grows downwards on the page
            var (left, top, right, bottom) = figure.Frame;
            AssertEvenlySpaced(places.Select(point => points.Steps[..(point.Index + 1)].Sum()), "cx", left, right);
            AssertEvenlySpaced(places.Select(point => -point.Item!.Value), "cy", top, bottom);

            void AssertEvenlySpaced(IEnumerable<int> values, string axis, double from, double to)
            {
                int[] value = [.. values];
                double[] pixel = [.. dots.Select(dot => (double)dot.Attribute(axis)!)];
                Assert.All(pixel, place => Assert.InRange(place, from, to));

                var (lowest, highest) = (value.IndexOf(value.Min()), value.IndexOf(value.Max()));
                var range = value[highest] - value[lowest];

                // 4% of room at each end, and equal values go in the middle
                var length = pixel[highest] - pixel[lowest];
                Assert.Equal(range == 0 ? 0 : (to - from) / 1.08, length, 0.03);
                if (range == 0) Assert.Equal((from + to) / 2, pixel[0], 0.03);

                for (var i = 0; i < value.Length; i++)
                {
                    var share = range == 0 ? 0 : (value[i] - value[lowest]) / (double)range;
                    Assert.Equal(pixel[lowest] + share * length, pixel[i], 0.03); // both are rounded to 0.01
                }
            }
        }).CheckOn(300);

    [Fact]
    public void ToSvg_ForAnyMarks_IsXmlWithoutNaNOrInfinity() =>
        Property.ForAll(
            HardPoints.Draw,
            Generate.Enum<Mark>().Array(1, 4),
            Generate.Tuple(Text, Generate.Boolean(), Generate.Boolean()),
            (drawn, marks, settings) =>
            {
                var (text, axes, limits) = settings;

                // without axes, x and y share one scale, so with units of 1e-270 and 1e270 nothing could be seen. There
                // they have the same unit
                var points = axes ? drawn : drawn with { AxisY = drawn.AxisY with { Unit = drawn.AxisX.Unit } };
                CoverHardAxes(points);
                Property.Cover(axes && limits && points.Steps.Length > 2, 10, "limits that cut off some points");
                var plot = points.NewPlot();
                (plot.Title, plot.XLabel, plot.Axes) = (text, text, axes);
                foreach (var mark in marks) Add(plot, mark, points.X, points.Y, text);
                if (limits && points.Steps.Length > 2) plot.XLimits = (points.X[0], points.X[1]);

                string svg;
                try
                {
                    svg = plot.ToSvg();
                }
                catch (InvalidOperationException error) when (!axes)
                {
                    AssertTooThin(error.Message);
                    Property.Cover(false, 20, "drawn without axes");
                    return;
                }

                Property.Cover(!axes, 20, "drawn without axes");
                var root = XElement.Parse(svg, LoadOptions.PreserveWhitespace);

                var elements = root.DescendantsAndSelf().ToArray();
                foreach (var attribute in elements.Attributes())
                {
                    // the last is what .NET writes for infinity, and Chrome draws nothing from 1e10 pixels on
                    Assert.DoesNotMatch(@"NaN|Infinity|\u221E|(?<![\d.])\d{11}", attribute.Value);
                }

                Assert.All(elements.Attributes("d"), path => Assert.StartsWith("M", path.Value));
                var written = Regex.Replace(text, "[\u0001\uFFFF\uD800]", "\uFFFD");
                Assert.Contains(elements, element => !element.HasElements && element.Value == written);
            }).CheckOn(300);

    [Fact]
    public void EveryMark_WhenOneValueCannotBeDrawn_NamesItAndLeavesThePlotAsItWas() =>
        Property.ForAll(
            HardPoints.Draw,
            Generate.Enum<Mark>().Where(mark => mark is not (Mark.Lines or Mark.Shapes)),
            Generate.Tuple(
                Generate.Boolean(),
                Generate.Between(0, 11),
                Generate.Elements(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 1.1e300, -1.1e300, 0)),
            (points, mark, damage) =>
            {
                var (isX, drawnPlace, bad) = damage;
                var (x, y) = (points.X, points.Y);
                var hasOnlyValues = mark is Mark.Histogram or Mark.BoxPlot;
                if (hasOnlyValues) (isX, y) = (false, points.X);

                // bars, histograms and box plots have linear axes, so they get a plot of their own
                var plot = NeedsLinearAxes(mark) ? new Plot() : points.NewPlot();

                // 0 can be drawn unless the axis is logarithmic, and NaN is a gap in a height
                var isLog = isX ? plot.LogX : plot.LogY;
                var isGap = double.IsNaN(bad) && !isX && !hasOnlyValues;
                if ((bad == 0 && !isLog) || isGap) bad = double.PositiveInfinity;
                var place = drawnPlace % x.Length;
                (isX ? x : y)[place] = bad;
                Property.Cover(isX, 25, "a bad x");
                Property.Cover(bad == 0, 2, "0 on a log axis");

                plot.Scatter([1], [1]);
                var before = plot.ToSvg();

                var error = Assert.Throws<ArgumentException>(() => Add(plot, mark, x, y, "label", asGiven: true));

                Assert.Matches($@"^\w+(\[0\])?\[{place}\] is ", error.Message);
                Assert.Equal(before, plot.ToSvg());
            }).CheckOn(300);

    /// <summary>Checks that the sizes in the message leave under 2 of the 800 by 450 pixels one way.</summary>
    private static void AssertTooThin(string message)
    {
        var sizes = Regex.Match(message, "scales, and (.+) across and (.+) up leave under 2 pixels one way");
        Assert.True(sizes.Success, message);

        var ratio = double.Parse(sizes.Groups[1].Value) / double.Parse(sizes.Groups[2].Value);
        Assert.True(450 * ratio < 2 || 800 / ratio < 2, message);
    }

    private static void CoverHardAxes(HardPoints points)
    {
        Property.Cover(points.AxisX.IsLog || points.AxisY.IsLog, 30, "a log axis");
        Property.Cover(Math.Abs(points.X[0]) is < 1e-200 or > 1e200, 10, "very small or large");
        Property.Cover(points.Heights.Contains(null), 10, "a gap");
        Property.Cover(points.Steps.Length == 1, 3, "a single point");
    }

    private static bool NeedsLinearAxes(Mark mark) => mark is Mark.Bars or Mark.Histogram or Mark.BoxPlot;

    /// <summary>
    /// Adds a line in place of a mark that the axes do not allow. A list of values has no gaps, so they are taken out,
    /// unless asGiven is true.
    /// </summary>
    private static void Add(Plot plot, Mark mark, double[] x, double[] y, string label, bool asGiven = false)
    {
        if (NeedsLinearAxes(mark) && (plot.LogX || plot.LogY))
        {
            plot.Line(x, y, label);
            return;
        }

        double[] heights = asGiven ? y : [.. y.Where(double.IsFinite)];
        switch (mark)
        {
            case Mark.Line: plot.Line(x, y, label); break;
            case Mark.Scatter: plot.Scatter(x, y, label); break;
            case Mark.FillBetween: plot.FillBetween(x, y, y, label); break;
            case Mark.ErrorBars: plot.ErrorBars(x, y, lower: y, upper: y, label); break;
            case Mark.Bars: plot.Bars(x, y, label); break;
            case Mark.Histogram: plot.Histogram(heights, label: label); break;
            case Mark.BoxPlot: plot.BoxPlot([label], [heights], label); break;
            case Mark.Lines:
                plot.LineAtX(x[^1], label);
                plot.LineAtY(heights[^1], label);
                break;
            case Mark.Shapes:
                plot.Segment((x[0], y[0]), (x[^1], heights[^1]));
                plot.Arrow((x[^1], y[0]), (x[0], heights[^1]));
                plot.Polygon([(x[0], y[0]), (x[^1], y[0]), (x[^1], heights[^1])], PlotColor.Rust);
                plot.Text((x[0], y[0]), label);
                break;
        }
    }
}
