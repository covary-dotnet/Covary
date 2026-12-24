# Covary.Plots

Charts as SVG for .NET 10 and 11.

```csharp
using Covary.Plots;

var plot = new Plot { Title = "Sine and cosine", XLabel = "x", YLabel = "y" };
plot.Function(Math.Sin, 0, 2 * Math.PI, label: "sin(x)");
plot.Function(Math.Cos, 0, 2 * Math.PI, label: "cos(x)");

plot.Save("plot.svg");
```

Data:

```csharp
using Covary.Plots;

double[] x = [0, 1, 2, 3, 4, 5];
double[] y = [0.1, 0.9, 4.2, 8.8, 16.1, 24.9];

var plot = new Plot();
plot.Scatter(x, y, label: "Data");
plot.Function(t => t * t, 0, 5, label: "x^2", color: PlotColor.Rust);

plot.Save("data.svg");
```

A function of two variables, with its gradient:

```csharp
using Covary.Plots;

double F(double x, double y) => Math.Exp(-x * x - 2 * y * y);

var map = new Plot { EqualScales = true };
map.HeatMap(F, (-2, 2), (-2, 2));
map.Contours(F, (-2, 2), (-2, 2));
map.VectorField((x, y) => (-2 * x * F(x, y), -4 * y * F(x, y)), (-2, 2), (-2, 2), PlotColor.White);

map.Save("map.svg", width: 640, height: 560);
```

| To draw | Use |
| --- | --- |
| Points, lines and functions | `Scatter`, `Line`, `Function` |
| Bands and areas | `FillBetween`, `FillUnder` |
| Groups and counts | `Bars`, `Histogram`, `BoxPlot` |
| Error bars | `ErrorBars` |
| Lines across the plot | `LineAtX`, `LineAtY` |
| Functions of two variables | `HeatMap`, `Contours` |
| Vector and slope fields | `VectorField`, `SlopeField` |
| Shapes and text | `Segment`, `Arrow`, `Circle`, `Rectangle`, `Polygon`, `Text` |
| Axes | `XLimits`, `YLimits`, `LogX`, `LogY`, `DateX`, `EqualScales`, `Axes` |
| Several plots in one file | `Figure` |
