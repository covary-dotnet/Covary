open Covary.Numerics.SpecialFunctions
// ----- example
// half-axes 2 and 1: m = 1 - (1 / 2)^2 = 0.75, and once round is 9.6884
let length = 4.0 * 2.0 * EllipticIntegral.E(squaredModulus = 0.75)

// a pendulum of 1 m, let go at 90 degrees: m = sin(45 degrees)^2 = 0.5, and it takes 2.3678 s to come back
let period = 4.0 * sqrt (1.0 / 9.81) * EllipticIntegral.K(squaredModulus = 0.5)
// ----- end
printfn $"{length:F4} {period:F4}"   // 9.6884 2.3678
