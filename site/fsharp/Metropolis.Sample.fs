open System
open Covary.Numerics.Distributions
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Sampling

// 7 heads in 10 tosses, of a coin that is probably fair, give or take 0.05
let prior = Normal.FromStandardDeviation(0.5, 0.05)
let logDensity (p: Vector<double>) = prior.LogDensity(p[0]) + Binomial(10, p[0]).LogProbability(7)

let initial, step, lower, upper = [| 0.5 |], [| 0.1 |], [| 0.0 |], [| 1.0 |]
let draws = Metropolis.Sample(logDensity, initial, step, Random(1), lower = lower, upper = upper)
printfn $"{draws.Mean(fun p -> p[0]):F2}"   // 0.52
