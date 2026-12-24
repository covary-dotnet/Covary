open System
open Covary.Numerics.SpecialFunctions
// ----- example
// a pendulum of 1 m, let go at 90 degrees: m = sin(45 degrees)^2 = 0.5. After 0.5 s it is at 0.4018, or 23 degrees
let struct (_, cn, dn) = EllipticFunction.Jacobi(u = 0.5 * sqrt 9.81, squaredModulus = 0.5)
let angle = 2.0 * asin (sqrt 0.5 * cn / dn)
// ----- end
printfn $"{angle:F4}"   // 0.4018
