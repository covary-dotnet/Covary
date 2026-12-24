open System
open Covary.Plots

let plot = Plot(Title = "Sine and cosine", XLabel = "x", YLabel = "y")
plot.Function(sin, 0, 2.0 * Math.PI, label = "sin(x)")
plot.Function(cos, 0, 2.0 * Math.PI, label = "cos(x)")

plot.Save("plot.svg")
