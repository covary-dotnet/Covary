module Covary.FromFSharp.Tests.TimeSeries

open System
open Xunit
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.TimeSeries

[<Fact>]
let ExponentialSmoothing_OfASteadyRise_GoesOnRising () =
    // 10 more each time, with a little noise
    let sales = Array.init 16 (fun i -> 100.0 + 10.0 * float i + (if i % 3 = 0 then 1.0 else -0.5))
    let rising = ExponentialSmoothing.Fit(sales, trend = true)
    let next = rising.PredictionIntervalAt(step = 1, probability = 0.95)
    let year = rising.PredictionIntervalForSum(steps = 4, probability = 0.95)

    Assert.Equal(10.0, rising.Trend, 0.5)
    Assert.Equal(260.0, rising.Predict 1, 3.0)
    Assert.InRange(rising.Predict 1, next.Lower, next.Upper)
    Assert.True(year.Lower < year.Upper)
    Assert.Equal(16, rising.Residuals.Length)
    Assert.True(Double.IsFinite rising.Aicc)

[<Fact>]
let ExponentialSmoothing_WithASeason_RepeatsIt () =
    // the period is an int and the trend a bool, so F# tells the two overloads apart
    let quarters = Array.init 16 (fun i -> [| 10.0; 20.0; 30.0; 20.0 |][i % 4] + 0.1 * float (i % 3))
    let seasonal = ExponentialSmoothing.Fit(quarters, period = 4)

    Assert.Equal(10.0, seasonal.Predict 1, 1.0)
    Assert.Equal(30.0, seasonal.Predict 3, 1.0)

let one = Matrix<float>.Identity 1
let reading = [| 2.0 |]

[<Fact>]
let KalmanFilter_AfterOneReading_IsHalfway () =
    // a start at 0 and a reading of 2, both with a variance of 1. A function in place of a matrix does the same
    let withMatrix = KalmanFilter(ReadOnlySpan [| 0.0 |], one)
    let withFunction = KalmanFilter(ReadOnlySpan [| 0.0 |], one)
    withMatrix.Update(reading, one, one)
    withFunction.Update(reading, (fun state -> state), one)

    for filter in [ withMatrix; withFunction ] do
        Assert.Equal(1.0, filter.Mean[0], 1e-12)
        Assert.Equal(0.5, filter.Covariance[0, 0], 1e-12)
        Assert.Equal(2.0, filter.NormalizedInnovationSquared, 1e-12) // 2^2 / (1 + 1)
        Assert.Equal(-1.0 - log (4.0 * Math.PI) / 2.0, filter.LogLikelihood, 1e-12)

    withMatrix.Predict(transition = one, noise = one)
    withFunction.Predict((fun state -> state), one)
    for filter in [ withMatrix; withFunction ] do
        Assert.Equal(1.5, filter.Covariance[0, 0], 1e-12)

[<Fact>]
let KalmanSmoother_AfterOneReading_GivesStructTuples () =
    let smoother = KalmanSmoother(ReadOnlySpan [| 0.0 |], one)
    smoother.Predict(one, 0.0 * one)
    smoother.Update(reading, one, one)

    let states = smoother.Smooth()
    let struct (mean, covariance) = states[0]
    Assert.Equal(2, states.Length)
    Assert.Equal(1.0, mean[0], 1e-9)
    Assert.Equal(0.5, covariance[0, 0], 1e-9)
