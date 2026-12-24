open Covary.Numerics.LinearAlgebra

let rows = [| [| 2.0; 1.0 |]; [| 1.0; 2.0 |] |]
let values = [| 4.0; 5.0 |]
let a = Matrix<double>.From(rows)
let b = Vector<double>.From(values)

printfn $"{a * b}"                                          // [13, 14]
printfn $"{Lu.Factorize(a).Solve(b)}"                       // [1, 2]
printfn $"{SymmetricEigen.Factorize(a).Values}"             // [3, 1]
