# Move from Math.NET

Most of what you do with Math.NET Numerics has a counterpart in Covary. This page shows the common calls side by side, and the few that run in both but give different numbers.

## The same work in Covary

Covary has no one-line helpers such as `Fit.Line` or `Normal.CDF`. You make an object once, and then ask it for as much as you want:

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;

// a.Solve(b)
var a = Matrix<double>.From([[4, 1], [1, 3]]);
Console.WriteLine(Lu<double>.Factorize(a).Solve([6, 7]));   // [1, 2]

// Fit.Line(x, y)
var line = LinearRegression.Fit([1, 2, 3, 4, 5], [3.7, 2.1, 1.5, 0.8, 0.6]);
Console.WriteLine($"{line.Intercept:F2} {line.Slopes[0]:F2}");   // 3.99 -0.75

// Normal.CDF(170, 10, 180) and Normal.InvCDF(170, 10, 0.95)
var heights = Normal.FromStandardDeviation(170, 10);
Console.WriteLine($"{heights.CumulativeProbability(180):F4}");   // 0.8413
Console.WriteLine($"{heights.Quantile(0.95):F1}");               // 186.4
```

```fsharp
open Covary.Numerics.Distributions
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Regression

// a.Solve(b)
let rows, b = [| [| 4.0; 1.0 |]; [| 1.0; 3.0 |] |], [| 6.0; 7.0 |]
printfn $"{Lu.Factorize(Matrix<double>.From(rows)).Solve(b)}"   // [1, 2]

// Fit.Line(x, y)
let x, y = [| 1.0; 2.0; 3.0; 4.0; 5.0 |], [| 3.7; 2.1; 1.5; 0.8; 0.6 |]
let line = LinearRegression.Fit(x, y)
printfn $"{line.Intercept:F2} {line.Slopes[0]:F2}"   // 3.99 -0.75

// Normal.CDF(170, 10, 180) and Normal.InvCDF(170, 10, 0.95)
let heights = Normal.FromStandardDeviation(170, 10)
printfn $"{heights.CumulativeProbability(180):F4}"   // 0.8413
printfn $"{heights.Quantile(0.95):F1}"               // 186.4
```

Both libraries can be in one project, so you can move one file at a time. Names such as `Normal` and `Matrix` are in both, so avoid opening both namespaces in the same file.

## Common calls

| To do | Math.NET | Covary |
| --- | --- | --- |
| Solve equations | `a.Solve(b)` | `Lu<double>.Factorize(a).Solve(b)` |
| Least squares | `a.QR().Solve(b)` | `Qr<double>.Factorize(a).SolveClosest(b)` |
| Eigenvalues, symmetric | `a.Evd().EigenValues` | `SymmetricEigen<double>.Factorize(a).Values` |
| Singular values | `a.Svd().S` | `Svd<double>.Factorize(a).Values` |
| Standard deviation | `values.StandardDeviation()` | `values.SampleStandardDeviation()` |
| Correlation | `Correlation.Pearson(x, y)` | `x.Correlation(y)` |
| Fit a line | `Fit.Line(x, y)` | `LinearRegression.Fit(x, y)` |
| Probability of exactly 3 | `Binomial.PMF(0.4, 10, 3)` | `new Binomial(10, 0.4).Probability(3)` |
| Where f is 0 | `FindRoots.OfFunction(f, 0, 1)` | `Root.Between(f, 0, 1)` |
| Integral | `Integrate.OnClosedInterval(f, 0, 2)` | `Integral.Between(f, 0, 2)` |
| Derivative | `Differentiate.FirstDerivative(f, 2)` | `Derivative.At(f, 2, largestStep: 0.5)` |
| Lines between points | `Interpolate.Linear(x, y).Interpolate(2.5)` | `LinearInterpolation.Through(x, y).At(2.5)` |
| Cubic spline | `Interpolate.CubicSpline(x, y).Interpolate(1.5)` | `CubicSpline.Natural(x, y).At(1.5)` |

[The full list](https://github.com/covary-org/Covary/blob/main/src/Covary.Numerics/ComingFrom.md) is much longer, and has NumPy and SciPy beside them.

## What gives another number

Check these first, because nothing warns you. The values are 3, 1, 4, 1, 5, 9, 2 and 6.

| What | Math.NET | Covary |
| --- | --- | --- |
| `values.Quantile(0.9)` estimates between the values in another way. `QuantileDefinition.R7` in Math.NET gives the same as Covary | 8.50 | 6.90 |
| A normal distribution fitted to the values. `Normal.Estimate` divides by $n - 1$, and `Normal.Fit` by $n$, which is the most likely | 2.75 | 2.57 |
| The first number of the Fourier transform of 1, 2, 3 and 4. `FourierOptions.Matlab` gives the same as Covary | 5 | 10 |
| Eigenvalues of a symmetric matrix come in the opposite order | smallest first | largest first |

The order of the arguments also differs. Covary's `Binomial` takes the number of trials first, `Triangular` takes the low, the most likely and the high, and `Pareto` takes the shape and then the smallest value. Write their names, as in `new Pareto(shape: 3, min: 1)`, and you cannot mix them up.

A flat array fills a Math.NET matrix column by column. `Matrix<double>.From` takes the rows.

## What throws

Where there is no good answer, Covary throws and says why. Math.NET returns a number or NaN:

| What | Math.NET | Covary |
| --- | --- | --- |
| Equations without a single answer | NaN and infinity | throws |
| The mean of numbers with a NaN among them | NaN | throws |
| A line between points, asked beyond the last one | carries on | throws |

## What each one has

Covary also has things that Math.NET Numerics leaves out: [tests and confidence intervals](/guide/compare-groups/), logistic and Poisson regression, linear and quadratic programs, stiff differential equations, and [charts](/guide/draw-charts/).

Stay with Math.NET if you need .NET Framework or anything older than .NET 10, or if you rely on its native providers, such as Intel's MKL. Covary is C# alone.
