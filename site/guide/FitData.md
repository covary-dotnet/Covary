# Fit a line or a curve

Find the line or curve that is closest to your data. Covary also tells you how sure it is, and where the next point may be.

## A straight line

```csharp
using Covary.Numerics.Regression;
using Covary.Plots;

double[] x = [0, 1, 2, 3, 4, 5];
double[] y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.0];

var line = LinearRegression.Fit(x, y);
Console.WriteLine($"{line.Intercept:F3} + {line.Slopes[0]:F3} x");   // 2.038 + 1.991 x

var slope = line.ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
Console.WriteLine($"{slope.Lower:F3} to {slope.Upper:F3}");          // 1.883 to 2.100

var plot = new Plot { XLabel = "x", YLabel = "y" };
plot.Scatter(x, y);
plot.Function(line.Predict, 0, 5);
plot.Save("line.svg");
```

```fsharp
open Covary.Numerics.Regression
open Covary.Plots

let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
let y = [| 2.1; 3.9; 6.2; 7.8; 10.1; 12.0 |]

let line = LinearRegression.Fit(x, y)
printfn $"{line.Intercept:F3} + {line.Slopes[0]:F3} x"   // 2.038 + 1.991 x

let slope = line.ConfidenceIntervalForSlope(input = 0, confidence = 0.95)
printfn $"{slope.Lower:F3} to {slope.Upper:F3}"          // 1.883 to 2.100

let plot = Plot(XLabel = "x", YLabel = "y")
plot.Scatter(x, y)
plot.Function((fun x -> line.Predict(x)), 0, 5)
plot.Save("line.svg")
```

![Six points close to a rising straight line](/guide/line.svg)

The slope is about 2. The program then prints its 95% confidence interval: intervals made this way contain the true slope 95% of the time. A wide one means that you need more data, or that the points are far from a line.

## Predict a new value

There are two questions here, with two answers. Where is the line at $x = 6$? And where will the next point be? The second range is wider, because single points are scattered around the line.

```csharp
using Covary.Numerics.Regression;

var line = LinearRegression.Fit([0, 1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1, 12.0]);
var mean = line.ConfidenceIntervalAt(6, confidence: 0.95);
var next = line.PredictionIntervalAt(6, probability: 0.95);

Console.WriteLine($"{line.Predict(6):F2}");                       // 13.99
Console.WriteLine($"line {mean.Lower:F2} to {mean.Upper:F2}");    // line 13.56 to 14.41
Console.WriteLine($"point {next.Lower:F2} to {next.Upper:F2}");   // point 13.37 to 14.61
```

```fsharp
open Covary.Numerics.Regression

let x, y = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |], [| 2.1; 3.9; 6.2; 7.8; 10.1; 12.0 |]
let line = LinearRegression.Fit(x, y)
let mean = line.ConfidenceIntervalAt(6.0, confidence = 0.95)
let next = line.PredictionIntervalAt(6.0, probability = 0.95)

printfn $"{line.Predict(6.0):F2}"                       // 13.99
printfn $"line {mean.Lower:F2} to {mean.Upper:F2}"      // line 13.56 to 14.41
printfn $"point {next.Lower:F2} to {next.Upper:F2}"     // point 13.37 to 14.61
```

Take care outside the range of your data. The fit cannot know whether the line goes on.

## Any other curve

`NonlinearRegression` fits a formula of your own. You write it with $x$ and the parameters $p$, and give a first guess at the parameters. This is $p_0 e^{-p_1 x}$:

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;

double[] x = [0, 1, 2, 3, 4, 5];
double[] y = [5.0, 3.1, 1.8, 1.1, 0.7, 0.4];

var curve = NonlinearRegression.Fit(x, y, (x, p) => p[0] * Dual.Exp(-p[1] * x), initial: [1, 1]);
Console.WriteLine($"{curve.Parameters[0]:F3}, {curve.Parameters[1]:F3}");   // 5.018, 0.501
```

```fsharp
open Covary.Numerics.Calculus
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Regression

let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
let y = [| 5.0; 3.1; 1.8; 1.1; 0.7; 0.4 |]
let initial = [| 1.0; 1.0 |]

let decay x (p: Vector<Dual>) = p[0] * Dual.Exp(-p[1] * Dual.op_Implicit (x: float))
let curve = NonlinearRegression.Fit(x, y, decay, initial)
printfn $"{curve.Parameters[0]:F3}, {curve.Parameters[1]:F3}"   // 5.018, 0.501
```

Use `Dual.Exp`, and not `Math.Exp`. A `Dual` carries its derivative with it, which tells the fit which way to move. The guess matters: from a poor one, the fit can stop at a worse curve, or find none.

If you do not know the formula at all, a [`GaussianProcess`](/library/gaussian-processes/gaussian-process/) fits a smooth curve without one.
