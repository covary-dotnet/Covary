module Covary.FromFSharp.Tests.Plots

open System
open System.IO
open Xunit
open Covary.Plots

let x = [| 1.0; 2.0; 3.0 |]
let y = [| 2.0; 1.0; 4.0 |]
let names = [| "a"; "b"; "c" |]

[<Fact>]
let Plot_WithItsProperties_SetsThemAtConstruction () =
    // limits are a Nullable of a struct tuple, so the tuple needs the word struct
    let plot =
        Plot(
            Title = "Title",
            XLabel = "across",
            YLabel = "up",
            LogX = true,
            LogY = true,
            Axes = true,
            XLimits = struct (1.0, 10.0),
            YLimits = struct (1.0, 10.0))
    plot.Line(x, y)

    let svg = plot.ToSvg()
    for text in [ "Title"; "across"; "up" ] do
        Assert.Contains(text, svg)
    Assert.True(plot.LogX && plot.LogY && plot.Axes)

[<Fact>]
let Data_InEveryChart_IsDrawn () =
    let low, high = [| 0.0; 0.0; 0.0 |], [| 5.0; 5.0; 5.0 |]
    let plot = Plot()
    plot.Scatter(x, y, label = "points", color = PlotColor.Rust)
    plot.Line(x, y, "line")
    plot.FillBetween(x, low, y, label = "band")
    plot.Bars(x, y, label = "bars")
    plot.Histogram(y, bins = 2, density = true, label = "histogram")
    plot.ErrorBars(x, y, margins = ReadOnlySpan [| 0.1; 0.1; 0.1 |], label = "margins")
    plot.ErrorBars(x, y, lower = low, upper = high, label = "ends", horizontal = true)
    plot.LineAtX(2.0, label = "at x")
    plot.LineAtY(2.0, label = "at y")
    plot.Function((fun x -> x * x), 0.0, 2.0, samples = 10, label = "function")
    plot.FillUnder((fun x -> x * x), 0.0, 2.0, fill = PlotColor.Green)

    let svg = plot.ToSvg(width = 400, height = 300)
    for label in [ "points"; "line"; "band"; "bars"; "histogram"; "margins"; "ends"; "at x"; "at y"; "function" ] do
        Assert.Contains(label, svg)

[<Fact>]
let Groups_WithNames_AreWrittenBelow () =
    let bars, boxes = Plot(), Plot()
    bars.Bars(names, y)
    boxes.BoxPlot(names, ReadOnlySpan [| x; y; x |])

    for name in names do
        Assert.Contains($">{name}<", bars.ToSvg())
        Assert.Contains($">{name}<", boxes.ToSvg())

/// How many lines and areas a picture has in its paths. Each begins with an M.
let lines (plot: Plot) = plot.ToSvg() |> Seq.filter (fun letter -> letter = 'M') |> Seq.length

[<Fact>]
let FunctionsOfTwoVariables_WithPlainTuples_AreDrawn () =
    // a tuple written out here becomes a struct tuple, as these methods have no overloads
    let square () = Plot(XLimits = struct (-2.0, 2.0), YLimits = struct (-2.0, 2.0))
    let heights, contours, vectors, slopes = square (), square (), square (), square ()
    heights.HeatMap((fun x y -> x * y), (-2.0, 2.0), (-2.0, 2.0))
    contours.Contours((fun x y -> x * y), (-2.0, 2.0), (-2.0, 2.0))
    vectors.VectorField((fun x y -> (y, x)), (-2.0, 2.0), (-2.0, 2.0), color = PlotColor.Rust)
    slopes.SlopeField((fun x _ -> x), x = (-2.0, 2.0), y = (-2.0, 2.0))

    // an empty plot has only the lines of its grid
    for plot in [ heights; contours; vectors; slopes ] do
        Assert.InRange(lines plot, lines (square ()) + 5, 100_000)

[<Fact>]
let Shapes_WithPlainTuples_AreDrawn () =
    let plot = Plot(EqualScales = true, Axes = false)
    let corners = [| struct (0.0, 0.0); struct (1.0, 0.0); struct (0.0, 1.0) |]
    plot.Segment((0.0, 0.0), (1.0, 1.0), color = PlotColor.Rust, width = 3.0)
    plot.Arrow((0.0, 0.0), ``to`` = (1.0, 1.0), color = PlotColor.Green)
    plot.Circle((0.5, 0.5), radius = 0.2, outline = PlotColor.Ink)
    plot.Rectangle((0.0, 0.0), 1.0, 0.5, fill = PlotColor.Apricot)
    plot.Polygon(corners, fill = PlotColor.Blue)
    plot.Text((0.5, 0.5), "middle", size = 12.0)

    // each has a colour of its own, and an arrow is a line with a triangle
    let svg = plot.ToSvg()
    Assert.Matches($"<path [^>]*{PlotColor.Rust}", svg)
    Assert.Matches($"<path [^>]*{PlotColor.Green}", svg)
    Assert.Matches($"<polygon [^>]*{PlotColor.Green}", svg)
    Assert.Matches($"<ellipse [^>]*{PlotColor.Ink}", svg)
    Assert.Matches($"<polygon [^>]*{PlotColor.Apricot}", svg)
    Assert.Matches($"<polygon [^>]*{PlotColor.Blue}", svg)
    Assert.Contains(">middle<", svg)

[<Fact>]
let Dates_OnTheAxis_BecomeNumbers () =
    let day = DateOnly(2024, 3, 1)
    let plot = Plot(DateX = true)
    plot.Line(ReadOnlySpan [| Plot.ToX day; Plot.ToX(day.AddDays 10) |], ReadOnlySpan [| 1.0; 2.0 |])

    Assert.True plot.DateX
    Assert.Equal(Plot.ToX day, Plot.ToX(DateTime(2024, 3, 1)))
    Assert.Contains("Mar", plot.ToSvg())

[<Fact>]
let PlotColor_FromItsParts_IsTheSame () =
    let color = PlotColor(255uy, 0uy, 16uy)

    Assert.Equal(color, PlotColor.FromHex "#ff0010")
    Assert.Equal((255uy, 0uy, 16uy), color.Deconstruct())

[<Fact>]
let Save_ForAPlotAndAFigure_WritesTheFile () =
    let plot = Plot(Title = "inside")
    plot.Line(x, y)
    let figure = Figure([| plot; plot |], [| plot |], Title = "around")
    let path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid()}.svg")
    try
        plot.Save(path, width = 640, height = 560)
        Assert.Contains("inside", File.ReadAllText path)
        figure.Save(path, width = 640, height = 560)
        Assert.Contains("around", File.ReadAllText path)
    finally
        File.Delete path

    Assert.Contains("inside", figure.ToSvg())
    Assert.Equal((2, 2), (figure.Rows.Count, figure.Rows[0].Count))
