open Covary.Numerics.Calculus
// ----- example
let area = Integral.Between((fun x -> Integral.Between((fun y -> x * y), 0, x)), 0, 1)   // a double integral: 1/8
// ----- end
printfn $"{area:F6}"   // 0.125000
