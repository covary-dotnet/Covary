open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Regression
open Covary.Numerics.Calculus
open Covary.Numerics.Statistics

// give an array a name before you pass it to a method, as many of them take a span
let hours = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
let readings = [| 5.0; 3.1; 1.8; 1.1; 0.7; 0.4 |]
let start = [| 1.0; 1.0 |]

// what C# writes as readings.Mean() and v.Norm is a function here
let v = Vector<double>.From(readings)
printfn $"{SampleStatistics.Mean<double>(readings):F3}"   // 2.017
printfn $"{VectorOperations.get_Norm v:F3}"               // 6.302

// a number does not become a Dual or a Variable by itself
let dual (x: float) = Dual.op_Implicit x
let curve = fun x (p: Vector<Dual>) -> p[0] * Dual.Exp(-p[1] * dual x)
let decay = NonlinearRegression.Fit(hours, readings, curve, start)
printfn $"{decay.Parameters[0]:F3}"                       // 5.018

// a range is a struct tuple
let range = struct (0.0, 1.0)
let y = DifferentialEquation.SolveAdaptively((fun _ y -> -2.0 * y), 1, range, tolerance = 1e-8)
printfn $"{y.At(1):F6}"                                   // 0.135335
