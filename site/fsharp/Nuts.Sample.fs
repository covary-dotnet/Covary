open System
open Covary.Numerics.Calculus
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Sampling

// five readings of a thermometer, where neither the temperature nor the size of its errors is known
let values = [| 20.4; 19.8; 20.6; 20.0; 20.7 |]
let readings = Vector<double>.From(values)
let number (x: float) = Variable.op_Implicit x
let logDensity (p: VariableVector) =
    let errors = (readings - p[0]) / p[1]
    -errors.Dot(errors) / number 2.0 - number 6.0 * Variable.Log(p[1])

let initial, spread, lower = [| 20.0; 1.0 |], [| 1.0; 1.0 |], [| -infinity; 0.0 |]
let draws = Nuts.Sample((fun p -> Gradient.ByReverseMode(logDensity, p)), initial, spread, Random(1), lower = lower)
printfn $"{draws.Mean(fun p -> p[0]):F1}"   // 20.3
