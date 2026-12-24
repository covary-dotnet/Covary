# Notes for F#

A few things work differently in F#, because Covary is written in C#.

## Name an array before you pass it

Many methods take a `ReadOnlySpan`. F# converts an array that has a name, but not one that you write inside the call.

```fsharp
open Covary.Numerics.LinearAlgebra

let values = [| 3.0; 4.0 |]
let v = Vector<double>.From(values)

printfn $"{v}"   // [3, 4]
```

## Some methods are functions

C# can add methods and properties to a type from outside. On a matrix, an added method works in F# as usual. On an array it does not, so `values.Mean()` is a call to a function: `SampleStatistics.Mean<double>(values)`. An added property, such as `v.Norm`, is a function with `get_` in front. Those of vectors are in `VectorOperations`, and those of matrices in `MatrixOperations`.

To pass a method to another one, wrap it: `(fun x -> normal.Density(x))`, and not `normal.Density`.

```fsharp
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Statistics

let values = [| 3.0; 4.0 |]
let v = Vector<double>.From(values)

printfn $"{SampleStatistics.Mean<double>(values)}"   // 3.5
printfn $"{VectorOperations.get_Norm v}"             // 5
```

## Numbers and ranges

In arithmetic, a number does not become a `Dual` or a `Variable` by itself, so convert it with `op_Implicit`. A range is a struct tuple.

```fsharp
open Covary.Numerics.Calculus

let dual (x: float) = Dual.op_Implicit x
let point = [| 3.0; 2.0 |]
let at = Gradient.At((fun p -> dual 5.0 * p[0] * p[1]), point)
printfn $"{at.Gradient}"   // [10, 15]

let range = struct (0.0, 1.0)
let f _ y = -2.0 * y
let y = DifferentialEquation.SolveAdaptively(f, initial = 1, range = range, tolerance = 1e-8)
printfn $"{y.At(1):F6}"    // 0.135335
```

## A short helper

If you use Covary often, a few lines at the top of a program make it read like the rest of your F#.

```fsharp
open System.Runtime.CompilerServices
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Statistics

let vector (values: float list) =
    let array = List.toArray values
    Vector<double>.From(array)

let matrix (rows: float list list) =
    let arrays = rows |> List.map List.toArray |> List.toArray
    Matrix<double>.From(arrays)

[<Extension>]
type Extensions =
    [<Extension>]
    static member Mean(values: float[]) = SampleStatistics.Mean<double>(values)

    [<Extension>]
    static member Norm(v: Vector<double>) = VectorOperations.get_Norm v

let a = matrix [ [ 2.0; 1.0 ]; [ 1.0; 2.0 ] ]
let b = vector [ 4.0; 5.0 ]
printfn $"{Lu.Factorize(a).Solve(b)}"       // [1, 2]
printfn $"{b.Norm():F3}"                    // 6.403
printfn $"{[| 4.0; 5.0; 9.0 |].Mean():F1}"   // 6.0
```
