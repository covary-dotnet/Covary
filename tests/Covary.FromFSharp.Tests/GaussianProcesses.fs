module Covary.FromFSharp.Tests.GaussianProcesses

open System
open Xunit
open Covary.GaussianProcesses
open Covary.GaussianProcesses.Kernels
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Optimization

let x = [| 0.0; 1.0; 2.0; 3.0; 4.0 |]
let y = [| 0.0; 0.8; 0.9; 0.1; -0.8 |]
let errors = Array.create 5 0.1

// the same input as a table with one column, and a point in it
let table = Matrix<float>.Create(5, 1, fun i _ -> x[i])
let point = [| 2.0 |]
let model = GaussianProcess(Rbf(lengthScale = 1.0, variance = 1.0), noiseVariance = 0.01)

let kernels: Kernel list =
    [ Rbf(1.0, 2.0)
      Matern12(1.0, 2.0)
      Matern32(1.0, 2.0)
      Matern52(lengthScale = 1.0, variance = 2.0)
      RationalQuadratic(lengthScale = 1.0, alpha = 1.5, variance = 2.0)
      Periodic(lengthScale = 1.0, period = 3.0, variance = 2.0)
      Linear(slopeVariance = 1.0, interceptVariance = 1.0, center = 0.0) ]

[<Fact>]
let Kernels_ThroughTheirBaseClass_AgreeWithThemselves () =
    let one, two = [| 1.0 |], [| 2.0 |]
    for kernel in kernels do
        let gradient = Array.zeroCreate<float> kernel.SettingCount
        kernel.WriteGradient(one, two, Span gradient)

        Assert.Equal(kernel.Covariance(1.0, 2.0), kernel.Covariance(one, two), 1e-12)
        Assert.Equal<float[]>(gradient, kernel.Gradient(1.0, 2.0).ToArray())
        Assert.Equal<float[]>(gradient, kernel.Gradient(one, two).ToArray())

        // the settings, written back as they were
        let same = kernel.WithLogSettings kernel.LogSettings
        Assert.Equal(kernel.Covariance(1.0, 2.0), same.Covariance(1.0, 2.0), 1e-12)

[<Fact>]
let Kernels_WithALengthScaleForEachInput_LeaveOutAFlatOne () =
    // the second input has such a long scale that it hardly counts
    let scales = [| 1.0; 1e6 |]
    let two = [ Rbf(scales, 1.0) :> Kernel; Matern12(scales, 1.0); Matern32(scales, 1.0); Matern52(scales, 1.0)
                RationalQuadratic(scales, 1.5, 1.0) ]
    for kernel in two do
        Assert.Equal(
            kernel.Covariance(ReadOnlySpan [| 0.0; 0.0 |], ReadOnlySpan [| 1.0; 0.0 |]),
            kernel.Covariance(ReadOnlySpan [| 0.0; 0.0 |], ReadOnlySpan [| 1.0; 5.0 |]),
            1e-9)

    let stationary: StationaryKernel = Rbf(scales, 1.0)
    Assert.Equal<float[]>(scales, stationary.LengthScales)
    Assert.Equal(Nullable 2, stationary.InputCount)

[<Fact>]
let Kernels_Combined_AddAndMultiply () =
    let first, second = Rbf(1.0, 3.0), Linear(1.0, 1.0, 0.0)
    let onInputs = Rbf(1.0, 2.0).On(0) + Linear(1.0, 1.0, 0.0).On(Range(1, 2))
    let origin, unit = [| 0.0; 0.0 |], [| 0.0; 1.0 |]

    Assert.Equal(5.0, (first + second).Covariance(1.0, 1.0), 1e-12) // 3, and 1 + 1 * 1
    Assert.Equal(6.0, (first * second).Covariance(1.0, 1.0), 1e-12)
    Assert.Equal(3.0, onInputs.Covariance(origin, unit), 1e-12)

[<Fact>]
let Fit_FromEveryInput_ComesCloseToTheReadings () =
    let posteriors =
        [ model.Fit(x, y); model.Fit(table, y); model.Fit(x, y, standardErrors = errors); model.Fit(table, y, errors) ]

    for posterior in posteriors do
        Assert.Equal(0.9, posterior.Predict(2.0).Mean, 0.05)
        Assert.Equal(0.9, posterior.Predict(point).Mean, 0.05)
        Assert.Equal(5, posterior.PredictLeaveOneOut().Length)
        Assert.Equal(2, posterior.PredictJoint(ReadOnlySpan [| 0.5; 1.5 |]).Mean.Length)
        Assert.Equal(5, posterior.PredictJoint(table).Mean.Length)
        Assert.Equal(5, posterior.NoiseVariances.Length)
        Assert.True posterior.FollowsReadings
        Assert.True(Double.IsFinite posterior.LogMarginalLikelihood)

[<Fact>]
let PredictObservation_InEveryWay_AddsItsNoise () =
    let posterior = model.Fit(x, y)
    let curve = posterior.Predict(2.0).Variance

    Assert.Equal(curve + 0.01, posterior.PredictObservation(2.0).Variance, 1e-9)
    Assert.Equal(curve + 0.01, posterior.PredictObservation(point).Variance, 1e-9)

    let measured = model.Fit(x, y, errors)
    let expected = measured.PredictObservation(2.0, standardError = 0.5).Variance
    Assert.Equal(expected, measured.PredictObservation(point, 0.5).Variance, 1e-12)
    Assert.True(expected > measured.Predict(2.0).Variance + 0.24)

[<Fact>]
let GaussianProcess_BeforeAnyReadings_HasItsPrior () =
    Assert.Equal(1.0, model.Prior(ReadOnlySpan [| 0.0; 1.0 |]).Covariance[0, 0], 1e-9)
    Assert.Equal(5, model.Prior(table).Mean.Length)
    Assert.Equal(0.01, model.NoiseVariance)
    Assert.False model.RequiresStandardErrors
    Assert.Equal(0.01, model.WithLogSettings(model.LogSettings).NoiseVariance, 1e-12)

// a mean of one's own
type Doubled() =
    interface IMeanFunction with
        member _.InputCount = Nullable 1
        member _.At x = 2.0 * x[0]

[<Fact>]
let Means_WrittenInCovaryAndInFSharp_AreUsedFarFromTheReadings () =
    let means: (IMeanFunction * float) list =
        [ ConstantMean 3.0, 3.0; LinearMean(slope = 2.0, intercept = 1.0), 201.0; ZeroMean(), 0.0; Doubled(), 200.0 ]

    for mean, expected in means do
        let posterior = GaussianProcess(Rbf(1.0, 1.0), noiseVariance = 0.01, mean = mean).Fit(x, y)
        Assert.Equal(expected, posterior.Predict(100.0).Mean, 1e-9)
        Assert.Equal(expected, mean.At(ReadOnlySpan [| 100.0 |]))

// a kernel of one's own: a constant
type Constant(variance: float) =
    inherit Kernel()
    override _.Covariance(_: ReadOnlySpan<float>, _: ReadOnlySpan<float>) = variance
    override _.SettingCount = 1
    override _.LogSettings = Vector<float>.From(ReadOnlySpan [| log variance |])
    override _.WithLogSettings settings = Constant(exp settings[0])
    override _.WriteGradient(_, _, destination) = destination[0] <- variance

[<Fact>]
let Kernel_WrittenInFSharp_CanBeFitted () =
    // a constant with a very wide prior is the mean of the readings
    let posterior = GaussianProcess(Constant 1e4, noiseVariance = 0.01).Fit(x, y)

    Assert.Equal(Array.average y, posterior.Predict(2.0).Mean, 1e-4)

[<Fact>]
let Train_FromEveryInput_KeepsTheBestStart () =
    // the starts are params in C#, and an array in F#
    let trainer = GaussianProcessTrainer(Bfgs<float>(tolerance = 1e-4, maxIterations = 100))
    let starts = [| model; GaussianProcess(Rbf(2.0, 1.0), noiseVariance = 0.1) |]
    let results =
        [ trainer.Train(x, y, starts)
          trainer.Train(table, y, starts)
          trainer.Train(x, y, standardErrors = errors, starts = starts)
          trainer.Train(table, y, errors, starts) ]

    for result in results do
        Assert.Equal(0.9, result.Posterior.Predict(2.0).Mean, 0.1)
        Assert.True(Object.ReferenceEquals(result.Optimization, result.Starts[result.BestStart].Optimization))
        Assert.True result.FollowsReadings
        Assert.IsType<Rbf>(result.Model.Kernel) |> ignore

[<Fact>]
let Results_MadeByHand_KeepTheirParts () =
    let mean, variance = Prediction(1.0, 4.0).Deconstruct()
    let failed = TrainingStart(null, "no answer")
    let best = OptimizationResult<float>(Vector<float>(1), 0.0, Vector<float>(1), 1, TerminationReason.Converged)
    let result = TrainingResult(model, model.Fit(x, y), best, [| failed; TrainingStart(best, null) |], 1)

    Assert.Equal((1.0, 4.0), (mean, variance))
    Assert.Equal(2.0, Prediction(1.0, 4.0).StandardDeviation)
    Assert.Equal("no answer", result.Starts[0].Failure)
    Assert.True result.Converged
