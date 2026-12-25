module Covary.FromFSharp.Tests.Algebra

open System
open Xunit
open Covary.Numerics.Algebra
open Covary.Numerics.Calculus
open Covary.Numerics.LinearAlgebra

// (x - 1)(x - 2) = 2 - 3x + x^2
let twoRoots = Polynomial(ReadOnlySpan [| 2.0; -3.0; 1.0 |])

[<Fact>]
let Polynomial_WithRoots1And2_FindsThem () =
    Assert.Equal(2, twoRoots.Degree)
    Assert.Equal(-3.0, twoRoots.Coefficients[1])
    Assert.Equal(0.0, twoRoots.At 2.0)
    let roots = twoRoots.RealRoots() |> Array.sort |> Array.map (fun root -> Math.Round(root, 9))
    Assert.Equal<float[]>([| 1.0; 2.0 |], roots)
    Assert.Equal(3.0, twoRoots.ComplexRoots() |> Array.sumBy _.Real, 1e-9)

[<Fact>]
let Polynomial_InCalculus_MatchesTheRules () =
    Assert.Equal(1.0, twoRoots.Derivative().At 2.0) // 2x - 3
    Assert.Equal(5.0 / 6.0, twoRoots.Integral(0.0, 1.0), 1e-12) // 2 - 3/2 + 1/3

[<Fact>]
let Polynomial_InAlgebra_AddsAndMultiplies () =
    // a number becomes a polynomial of degree 0
    let three = Polynomial.op_Implicit 3.0

    Assert.Equal(5.0, (twoRoots + three).At 0.0)
    Assert.Equal(-1.0, (twoRoots - three).At 0.0)
    Assert.Equal(6.0, (twoRoots * three).At 0.0)
    Assert.Equal(-2.0, (-twoRoots).At 0.0)

[<Fact>]
let RootBetween_ForXSquaredMinus2_IsTheSquareRootOf2 () =
    Assert.Equal(sqrt 2.0, Root.Between((fun x -> x * x - 2.0), 0.0, 2.0), 1e-9)
    Assert.Equal(sqrt 2.0, Root.Between((fun x -> x * x - 2.0), from = 0.0, ``to`` = 2.0), 1e-9)

[<Fact>]
let RootNear_ForACircleAndALine_IsWhereTheyMeet () =
    // x^2 + y^2 = 2 and x = y
    let two = Dual.op_Implicit 2.0
    let root =
        Root.Near(
            (fun p -> Vector<Dual>.From(ReadOnlySpan [| p[0] * p[0] + p[1] * p[1] - two; p[0] - p[1] |])),
            initial = ReadOnlySpan [| 2.0; 0.5 |])

    Assert.Equal(1.0, root[0], 1e-9)
    Assert.Equal(1.0, root[1], 1e-9)
