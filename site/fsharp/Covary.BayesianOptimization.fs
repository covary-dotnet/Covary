open System
open Covary.BayesianOptimization

let f x y = (x - 1.0) ** 2.0 + (y + 2.0) ** 2.0

let lower, upper = [| -5.0; -5.0 |], [| 5.0; 5.0 |]
let search = BayesianOptimizer(lower, upper, Goal.Minimize, Random(1))
for _ in 1 .. 20 do
    let next = search.Suggest().X
    search.Observe(next, score = f next[0] next[1])

printfn $"{search.Best.X[0]:F1}, {search.Best.X[1]:F1}"   // 1.0, -2.0
