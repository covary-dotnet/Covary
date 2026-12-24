open Covary.Numerics.LinearAlgebra
let rows = [| [| 1.0; 0.0 |]; [| 1.0; 1.0 |]; [| 1.0; 2.0 |] |]
let readings, zeros = [| 1.0; 3.0; 5.0 |], [| 0.0; 0.0 |]
let x = Matrix<double>.From(rows)
let y = Vector<double>.From(readings)
let start = Vector<double>.From(zeros)
// ----- example
open Covary.Numerics.Calculus
open Covary.Numerics.Optimization

// least squares, where x is a Matrix with a row for each reading, and y a Vector
let loss (w: VariableVector) =
    let errors = x * w - VariableVector.op_Implicit y
    errors.Dot(errors)

let fit = Bfgs(1e-6, 200).Minimize((fun w -> Gradient.ByReverseMode(loss, w)), start)
// ----- end
printfn $"{fit.Position[0]:F3} {fit.Position[1]:F3}"   // 1.000 2.000
