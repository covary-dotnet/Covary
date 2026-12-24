# Calculus

Find a slope, an area, or the solution of a differential equation. You give the function as code, and get numbers back, not a formula.

## Derivatives

```csharp
using Covary.Numerics.Calculus;

var slope = Derivative.At(Math.Sin, 0, largestStep: 1);
Console.WriteLine($"{slope:F6}");   // 1.000000
```

```fsharp
open Covary.Numerics.Calculus

let slope = Derivative.At(sin, 0, largestStep = 1)
printfn $"{slope:F6}"   // 1.000000
```

`Derivative` tries smaller and smaller steps on both sides of $x$, and starts at `largestStep`. The function must have a value that far out, and be smooth near $x$.

For a function of several inputs, write it with `Dual`. It applies the rules of calculus to each step, so the slopes are exact apart from rounding. Here $f(x, y) = x^2 y$, so the gradient is $(2xy, x^2)$:

```csharp
using Covary.Numerics.Calculus;

var at = Gradient.At(p => p[0] * p[0] * p[1], [3, 2]);
Console.WriteLine(at.Value);      // 18
Console.WriteLine(at.Gradient);   // [12, 9]
```

```fsharp
open Covary.Numerics.Calculus

let point = [| 3.0; 2.0 |]
let at = Gradient.At((fun p -> p[0] * p[0] * p[1]), point)
printfn $"{at.Value}"      // 18
printfn $"{at.Gradient}"   // [12, 9]
```

## Integrals

A limit can be infinite. The area under $e^{-x^2}$ from minus infinity to infinity is $\sqrt{\pi}$:

```csharp
using Covary.Numerics.Calculus;

const double Infinity = double.PositiveInfinity;
var square = Integral.Between(x => x * x, 0, 3);
var bell = Integral.Between(x => Math.Exp(-x * x), -Infinity, Infinity);

Console.WriteLine($"{square:F6}");   // 9.000000
Console.WriteLine($"{bell:F6}");     // 1.772454
```

```fsharp
open Covary.Numerics.Calculus

let square = Integral.Between((fun x -> x * x), 0, 3)
let bell = Integral.Between((fun x -> exp (-x * x)), -infinity, infinity)

printfn $"{square:F6}"   // 9.000000
printfn $"{bell:F6}"     // 1.772454
```

If the area is infinite, as for $1/x$ from 0 to 1, it throws a `CalculationException` and does not give a large number that looks like an answer.

## Differential equations

You know how fast something changes, and where it starts. For $y' = -2y$ with $y(0) = 1$, the answer is $y = e^{-2t}$:

```csharp
using Covary.Numerics.Calculus;

var y = DifferentialEquation.SolveAdaptively(
    (t, y) => -2 * y, initial: 1, range: (0, 1), tolerance: 1e-8);

Console.WriteLine($"{y.At(0.5):F6}");   // 0.367879
Console.WriteLine($"{y.At(1):F6}");     // 0.135335
```

```fsharp
open Covary.Numerics.Calculus

let range = struct (0.0, 1.0)
let f _ y = -2.0 * y
let y = DifferentialEquation.SolveAdaptively(f, initial = 1, range = range, tolerance = 1e-8)

printfn $"{y.At(0.5):F6}"   // 0.367879
printfn $"{y.At(1):F6}"     // 0.135335
```

`SolveAdaptively` takes small steps where the answer changes fast, and large ones where it does not. You can ask for the value at any time in the range.
