module Covary.FromFSharp.Tests.BayesianOptimization

open System
open Xunit
open Covary.BayesianOptimization
open Covary.Numerics.LinearAlgebra

[<Fact>]
let BayesianOptimizer_AfterAFewScores_KnowsTheBest () =
    let lower, upper = [| -5.0 |], [| 5.0 |]
    let search = BayesianOptimizer(lower, upper, Goal.Maximize, Random 1)

    // the highest is at 1
    for x in [ -4.0; -1.0; 1.0; 3.0 ] do
        search.Observe(ReadOnlySpan [| x |], score = -((x - 1.0) ** 2.0))
    search.ObserveFailure(ReadOnlySpan [| 5.0 |])
    let next = search.Suggest()

    Assert.InRange(next.X[0], -5.0, 5.0)
    Assert.Equal(1.0, search.Best.X[0])
    Assert.Equal(0.0, search.Best.Score)
    Assert.Equal(0.0, search.Predict(ReadOnlySpan [| 1.0 |]).Mean, 1.0)

    // a Nullable, as F# sees it
    match Option.ofNullable next.ExpectedImprovement with
    | Some improvement -> Assert.True(improvement >= 0.0)
    | None -> Assert.Fail "the model chose the point"

[<Fact>]
let Trial_TakenApart_GivesItsPointAndScore () =
    let x, score = Trial(Vector<float>.From(ReadOnlySpan [| 2.0 |]), 3.0).Deconstruct()

    Assert.Equal((2.0, 3.0), (x[0], score))

[<Fact>]
let Suggestion_TakenApart_GivesItsPointAndExpectedImprovement () =
    let suggestion = Suggestion(Vector<float>.From(ReadOnlySpan [| 2.0 |]), Nullable 0.5)
    let x, improvement = suggestion.Deconstruct()

    Assert.Equal((2.0, Nullable 0.5), (x[0], improvement))
