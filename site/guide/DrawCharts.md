# Draw a chart

Draw points, lines, histograms and heat maps. Make a `Plot`, add what you want to see, and save it as an SVG, which stays sharp at any size.

## Points and a line

```csharp
using Covary.Plots;

double[] x = [0, 1, 2, 3, 4, 5];
double[] y = [0.1, 0.9, 4.2, 8.8, 16.1, 24.9];

var plot = new Plot { Title = "A parabola", XLabel = "x", YLabel = "y" };
plot.Scatter(x, y, label: "Data");
plot.Function(x => x * x, 0, 5, label: "x^2", color: PlotColor.Rust);
plot.Save("points.svg");
```

```fsharp
open Covary.Plots

let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
let y = [| 0.1; 0.9; 4.2; 8.8; 16.1; 24.9 |]

let plot = Plot(Title = "A parabola", XLabel = "x", YLabel = "y")
plot.Scatter(x, y, label = "Data")
plot.Function((fun x -> x * x), 0, 5, label = "x^2", color = PlotColor.Rust)
plot.Save("points.svg")
```

![Six points beside the curve of x squared](/guide/points.svg)

What you add later is drawn on top. A series with a label gets a line in the legend.

## A histogram

With `density: true`, the bars have a total area of 1. You can then compare them with the density of a distribution:

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.Sampling;
using Covary.Plots;

var normal = Normal.FromStandardDeviation(mean: 0, standardDeviation: 1);

var plot = new Plot { XLabel = "x", YLabel = "Density" };
plot.Histogram(normal.Sample(new PhiloxRandom(seed: 1), count: 1000), density: true);
plot.Function(normal.Density, -4, 4, color: PlotColor.Rust);
plot.Save("histogram.svg");
```

```fsharp
open Covary.Numerics.Distributions
open Covary.Numerics.Sampling
open Covary.Plots

let normal = Normal.FromStandardDeviation(mean = 0, standardDeviation = 1)

let plot = Plot(XLabel = "x", YLabel = "Density")
plot.Histogram(normal.Sample(PhiloxRandom(seed = 1), count = 1000), density = true)
plot.Function((fun x -> normal.Density(x)), -4, 4, color = PlotColor.Rust)
plot.Save("histogram.svg")
```

![A histogram of 1000 values with a bell curve over it](/guide/histogram.svg)

## A function of two inputs

A heat map shows the height at each point as a colour, and contours join the points of equal height.

```csharp
using Covary.Plots;

double F(double x, double y) => Math.Exp(-x * x - 2 * y * y);

var map = new Plot { EqualScales = true };
map.HeatMap(F, (-2, 2), (-2, 2));
map.Contours(F, (-2, 2), (-2, 2));
map.Save("map.svg", width: 640, height: 560);
```

```fsharp
open Covary.Plots

let f x y = exp (-x * x - 2.0 * y * y)
let range = struct (-2.0, 2.0)

let map = Plot(EqualScales = true)
map.HeatMap(f, range, range)
map.Contours(f, range, range)
map.Save("map.svg", width = 640, height = 560)
```

![A heat map of an oval hill, with contours](/guide/map.svg)

`ToSvg` gives the same picture as text, to put in a web page. For several charts in one picture, use a [`Figure`](/library/plots/figure/).
