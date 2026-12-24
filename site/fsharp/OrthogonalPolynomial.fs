open Covary.Numerics.LinearAlgebra
open Covary.Numerics.SpecialFunctions
let x = [| 0.0; 0.5; 1.0 |]
// ----- example
let rows = Matrix<double>.Create(x.Length, 31, fun i n -> OrthogonalPolynomial.Chebyshev(n, x[i]))
// ----- end
printfn $"{rows.Rows} {rows.Columns} {rows[2, 30]}"   // 3 31 1
