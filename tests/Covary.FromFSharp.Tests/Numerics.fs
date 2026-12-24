module Covary.FromFSharp.Tests.Numerics

open System
open Xunit
open Covary.Numerics
open Covary.Numerics.Algebra
open Covary.Numerics.LinearAlgebra

[<Fact>]
let Exceptions_CanBeCaughtByTheirType () =
    let caught =
        try
            Lu<float>.Factorize(Matrix<float>(2, 2)).Solve(ReadOnlySpan [| 1.0; 1.0 |]) |> ignore
            "nothing"
        with
        | :? CalculationException as error when error.Message <> "" -> "calculation"
        | :? ArgumentException -> "argument"

    Assert.Equal("calculation", caught)
    Assert.Throws<ArgumentException>(fun () -> Root.Between((fun x -> x * x + 1.0), 0.0, 1.0) |> ignore) |> ignore

[<Fact>]
let CalculationException_CanBeThrown () =
    let thrown = CalculationException("no answer", innerException = null)

    Assert.Equal("no answer", Assert.Throws<CalculationException>(Action(fun () -> raise thrown)).Message)
