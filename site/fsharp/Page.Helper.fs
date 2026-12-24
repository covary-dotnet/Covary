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
