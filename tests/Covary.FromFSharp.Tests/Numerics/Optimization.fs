module Covary.FromFSharp.Tests.Optimization

open System
open Xunit
open Covary.Numerics.Calculus
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Optimization

// (x - 1)^2 + (y - 2)^2 is 0 at (1, 2)
let bowl (p: Vector<float>) = (p[0] - 1.0) ** 2.0 + (p[1] - 2.0) ** 2.0

let bowlWithGradient (p: Vector<float>) =
    Evaluation<float>(bowl p, Vector<float>.From(ReadOnlySpan [| 2.0 * (p[0] - 1.0); 2.0 * (p[1] - 2.0) |]))

let start = [| 4.0; -3.0 |]

let isTheBottom (result: OptimizationResult<float>) =
    Assert.Equal(1.0, result.Position[0], 1e-3)
    Assert.Equal(2.0, result.Position[1], 1e-3)
    Assert.Equal(TerminationReason.Converged, result.Reason)

[<Fact>]
let Minimum_OfAParabola_IsAStructTuple () =
    let struct (position, value) = Minimum.Between((fun x -> (x - 1.0) ** 2.0 + 3.0), -2.0, 4.0)

    Assert.Equal(1.0, position, 1e-6)
    Assert.Equal(3.0, value, 1e-9)

[<Fact>]
let OptimizersWithAGradient_ThroughTheirInterface_FindTheBottom () =
    let optimizers: IGradientOptimizer<float> list =
        [ Bfgs(tolerance = 1e-6, maxIterations = 100)
          LimitedMemoryBfgs(tolerance = 1e-6, maxIterations = 100)
          GradientDescent(learningRate = 0.1, tolerance = 1e-6, maxIterations = 1000)
          Adam(learningRate = 0.1, tolerance = 1e-6, maxIterations = 5000)
          Adam(0.1, 1e-6, 5000, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) ]

    for optimizer in optimizers do
        isTheBottom (optimizer.Minimize((fun p -> bowlWithGradient p), start))

[<Fact>]
let Bfgs_WithAGradientFromCovary_FindsTheBottom () =
    // the same bowl, written once with Dual
    let one, two = Dual.op_Implicit 1.0, Dual.op_Implicit 2.0
    let search = Bfgs<float>(1e-6, 100)

    isTheBottom (
        search.Minimize((fun p -> Gradient.At((fun q -> (q[0] - one) ** two + (q[1] - two) ** two), p)), start))

[<Fact>]
let LimitedMemoryBfgs_WithAndWithoutAGradient_KeepsToTheLimits () =
    // the bottom is at (1, 2), so with x of at most 0 the best is (0, 2)
    let search = LimitedMemoryBfgs<float>(1e-6, 100)
    let highest = [| 0.0; 10.0 |]
    let inside = [| -4.0; -3.0 |]

    Assert.Equal(0.0, search.Minimize(bowlWithGradient, inside, upper = highest).Position[0], 1e-6)
    Assert.Equal(0.0, search.Minimize(bowl, inside, upper = highest).Position[0], 1e-6)
    isTheBottom (search.Minimize(bowl, start))

[<Fact>]
let SearchesWithoutAGradient_FindTheBottom () =
    let simplex = NelderMead<float>(initialStep = 0.5, tolerance = 1e-9, maxIterations = 1000)
    let lower, upper = [| -5.0; -5.0 |], [| 5.0; 5.0 |]
    let evolution = DifferentialEvolution(tolerance = 1e-9, maxIterations = 1000)

    isTheBottom (simplex.Minimize((fun p -> (p[0] - 1.0) ** 2.0 + (p[1] - 2.0) ** 2.0), start))
    isTheBottom (evolution.Minimize((fun p -> bowl p), lower, upper, Random 1))

[<Fact>]
let OptimizationResult_TakenApart_GivesEveryPart () =
    let made =
        OptimizationResult<float>(
            Vector<float>.From start, 7.0, Vector<float>.From start, 3, TerminationReason.MaximumIterations)
    let position, value, gradient, iterations, reason = made.Deconstruct()

    Assert.Equal((4.0, 7.0, -3.0, 3), (position[0], value, gradient[1], iterations))
    match reason with
    | TerminationReason.MaximumIterations -> ()
    | other -> Assert.Fail $"{other}"

// at most 4 of both together, and at most 3 of the first
let limits =
    [| LinearConstraint.AtMost(ReadOnlySpan [| 1.0; 1.0 |], 4.0)
       LinearConstraint.Between(ReadOnlySpan [| 1.0; 0.0 |], 0.0, 3.0) |]

let zeros = [| 0.0; 0.0 |]

[<Fact>]
let LinearProgram_WithTwoLimits_StopsAtTheirCorner () =
    // 3x + 2y is highest at (3, 1), and allowing 1 more of both is worth 2
    let best = LinearProgram.Maximize(ReadOnlySpan [| 3.0; 2.0 |], limits, lower = zeros)

    Assert.Equal(11.0, best.Value, 1e-9)
    Assert.Equal(3.0, best.Position[0], 1e-9)
    Assert.Equal(2.0, best.ShadowPrices[0], 1e-9)

    // and the lowest is at (0, 0), or at 1 of the second where at least 1 is needed
    let needed = [| LinearConstraint.AtLeast(ReadOnlySpan [| 0.0; 1.0 |], 1.0) |]
    Assert.Equal(2.0, LinearProgram.Minimize(ReadOnlySpan [| 3.0; 2.0 |], needed, zeros).Value, 1e-9)

[<Fact>]
let IntegerProgram_WithHalfALimit_RoundsItsAnswerDown () =
    // at most 3.5 in total, so 3 whole ones, unless the second may be a fraction
    let limit = [| LinearConstraint.AtMost(ReadOnlySpan [| 1.0; 1.0 |], 3.5) |]
    let ones = ReadOnlySpan [| 1.0; 1.0 |]
    let whole = IntegerProgram.Maximize(ones, limit, zeros)
    let mixed = IntegerProgram.Maximize(ones, limit, zeros, fractional = ReadOnlySpan [| 1 |])

    Assert.Equal(3.0, whole.Value, 1e-9)
    Assert.Equal(3.0, whole.Position[0] + whole.Position[1], 1e-9)
    Assert.Equal(3.5, mixed.Value, 1e-9)
    Assert.Equal(0.0, IntegerProgram.Minimize(ones, limit, zeros).Value, 1e-9)

[<Fact>]
let QuadraticProgram_WithSharesThatAddUp_SplitsThemEvenly () =
    // x^2 + y^2 with x + y = 1 is lowest at (0.5, 0.5), where it is 0.5, and has the slope 2x = 1
    let whole = [| LinearConstraint.Exactly(ReadOnlySpan [| 1.0; 1.0 |], 1.0) |]
    let best = QuadraticProgram.Minimize(2.0 * Matrix<float>.Identity 2, zeros, whole, zeros)

    Assert.Equal(0.5, best.Position[0], 1e-9)
    Assert.Equal(0.5, best.Value, 1e-9)
    Assert.Equal(1.0, best.ShadowPrices[0], 1e-9)

[<Fact>]
let LinearConstraint_Read_GivesWhatWasWritten () =
    let limit = LinearConstraint.AtLeast(ReadOnlySpan [| 1.0; 2.0 |], lower = 3.0)

    Assert.Equal(2.0, limit.Factors[1])
    Assert.Equal((3.0, infinity), (limit.Lower, limit.Upper))
