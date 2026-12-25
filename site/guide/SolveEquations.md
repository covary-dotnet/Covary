# Solve equations

Solve a set of linear equations, one equation in $x$, or a polynomial. Each has a method of its own.

## Linear equations

Write the numbers in front of the unknowns as a matrix $A$, and the right-hand sides as a vector $b$. For $2x + y = 4$ and $x + 2y = 5$:

```csharp
using Covary.Numerics.LinearAlgebra;

var a = Matrix<double>.From([[2, 1], [1, 2]]);
var x = Lu<double>.Factorize(a).Solve([4, 5]);

Console.WriteLine(x);       // [1, 2]
Console.WriteLine(a * x);   // [4, 5]
```

```fsharp
open Covary.Numerics.LinearAlgebra

let rows, b = [| [| 2.0; 1.0 |]; [| 1.0; 2.0 |] |], [| 4.0; 5.0 |]
let a = Matrix<double>.From(rows)
let x = Lu.Factorize(a).Solve(b)

printfn $"{x}"       // [1, 2]
printfn $"{a * x}"   // [4, 5]
```

So $x = 1$ and $y = 2$. `Lu` splits $A$ into two triangular matrices, which are quick to solve. Keep what `Factorize` returns if you have several right-hand sides, because that is the slow part.

If one equation is a combination of the others, there is no single answer, and `Solve` throws a `CalculationException`. Check `IsSingular` first if that can happen. If $A$ is symmetric and positive definite, as a covariance matrix usually is, `Cholesky` is faster. It throws if $A$ is not positive definite.

## More equations than unknowns

With more equations than unknowns, there is usually no exact answer. `Qr` finds the closest one, where the sum of the squared errors is smallest.

```csharp
using Covary.Numerics.LinearAlgebra;

// the line a + b t closest to (0, 1), (1, 3) and (2, 4)
var a = Matrix<double>.From([[1, 0], [1, 1], [1, 2]]);
var line = Qr<double>.Factorize(a).SolveClosest([1, 3, 4]);

Console.WriteLine($"{line[0]:F4} + {line[1]:F4} t");   // 1.1667 + 1.5000 t
```

```fsharp
open Covary.Numerics.LinearAlgebra

// the line a + b t closest to (0, 1), (1, 3) and (2, 4)
let rows, y = [| [| 1.0; 0.0 |]; [| 1.0; 1.0 |]; [| 1.0; 2.0 |] |], [| 1.0; 3.0; 4.0 |]
let line = Qr.Factorize(Matrix<double>.From(rows)).SolveClosest(y)

printfn $"{line[0]:F4} + {line[1]:F4} t"   // 1.1667 + 1.5000 t
```

To fit a line to data, [`LinearRegression`](/guide/fit-data/) does this for you, and says how sure the answer is.

## One equation in x

Move everything to one side, so that you look for $f(x) = 0$. Then give two points where $f$ has different signs, and `Root.Between` finds a crossing between them. For $\cos x = x$:

```csharp
using Covary.Numerics.Algebra;

var x = Root.Between(x => Math.Cos(x) - x, 0, 1);
Console.WriteLine($"{x:F6}");   // 0.739085
```

```fsharp
open Covary.Numerics.Algebra

let x = Root.Between((fun x -> cos x - x), 0, 1)
printfn $"{x:F6}"   // 0.739085
```

Here $\cos x - x$ is 1 at $x = 0$ and about $-0.46$ at $x = 1$. If you do not know where the signs differ, [draw the function](/guide/draw-charts/) first.

## Polynomials

`Polynomial` finds all of the roots at once, with no starting points. The constant comes first, so this is $x^3 - 6x^2 + 11x - 6$:

```csharp
using Covary.Numerics.Algebra;

var roots = new Polynomial(-6, 11, -6, 1).RealRoots();
Console.WriteLine(string.Join(", ", roots.Select(x => $"{x:F4}")));   // 1.0000, 2.0000, 3.0000
```

```fsharp
open Covary.Numerics.Algebra

let coefficients = [| -6.0; 11.0; -6.0; 1.0 |]
let roots = Polynomial(coefficients).RealRoots()
printfn $"{roots[0]:F4}, {roots[1]:F4}, {roots[2]:F4}"   // 1.0000, 2.0000, 3.0000
```

`RealRoots` leaves out complex roots. `ComplexRoots` gives every one.
