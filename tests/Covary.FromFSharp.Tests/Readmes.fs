/// Every C# example of the READMEs in src, in F#, with the result that the README gives.
module Covary.FromFSharp.Tests.Readmes

open System
open System.IO
open Xunit
open Covary.BayesianOptimization
open Covary.Data
open Covary.GaussianProcesses
open Covary.GaussianProcesses.Kernels
open Covary.Numerics.Algebra
open Covary.Numerics.Calculus
open Covary.Numerics.Distributions
open Covary.Numerics.LinearAlgebra
open Covary.Numerics.Optimization
open Covary.Numerics.Regression
open Covary.Numerics.Sampling
open Covary.Numerics.Statistics
open Covary.Plots

[<Fact>]
let Numerics_LinearAlgebra () =
    let a = Matrix<float>.From(ReadOnlySpan [| [| 2.0; 1.0 |]; [| 1.0; 2.0 |] |])
    let b = Vector<float>.From(ReadOnlySpan [| 4.0; 5.0 |])

    Assert.Equal("[13, 14]", $"{a * b}")
    Assert.Equal("[1, 2]", $"{Lu<float>.Factorize(a).Solve b}")
    Assert.Equal("[3, 1]", $"{SymmetricEigen<float>.Factorize(a).Values}")

[<Fact>]
let Numerics_Calculus () =
    Assert.Equal("1.000000", $"{Derivative.At(sin, 0.0, largestStep = 1.0):F6}")
    Assert.Equal("0.746824", $"{Integral.Between((fun x -> exp (-x * x)), 0.0, 1.0):F6}")

    // y' = -2y, y(0) = 1
    let slope (_: float) (y: float) = -2.0 * y
    let y = DifferentialEquation.SolveAdaptively(slope, initial = 1.0, range = struct (0.0, 1.0), tolerance = 1e-8)
    Assert.Equal("0.135335", $"{y.At 1.0:F6}")

[<Fact>]
let Numerics_RootsAndMinima () =
    Assert.Equal("1.414214", $"{Root.Between((fun x -> x * x - 2.0), 0.0, 2.0):F6}")

    // the Rosenbrock function, with its minimum at (1, 1)
    let f (p: Vector<float>) = (1.0 - p[0]) ** 2.0 + 100.0 * (p[1] - p[0] * p[0]) ** 2.0
    let search = NelderMead<float>(initialStep = 0.5, tolerance = 1e-8, maxIterations = 1000)
    let minimum = search.Minimize(f, ReadOnlySpan [| -1.0; 2.0 |]).Position
    Assert.Equal("1.0000, 1.0000", $"{minimum[0]:F4}, {minimum[1]:F4}")

[<Fact>]
let Numerics_Statistics () =
    let x = [| 4.1; 5.0; 5.2; 5.6; 5.9; 6.3; 6.4; 7.2 |]
    let y = [| 5.8; 6.6; 7.0; 7.1; 7.5; 7.9; 8.3; 11.6 |]
    let mean, deviation = SampleStatistics.Mean<float> x, SampleStatistics.SampleStandardDeviation<float> x
    let interval = ConfidenceInterval.ForMean(x, confidence = 0.95)

    Assert.Equal("5.713 0.960", $"{mean:F3} {deviation:F3}")
    Assert.Equal("4.91 to 6.51", $"{interval.Lower:F2} to {interval.Upper:F2}")
    Assert.Equal("p = 0.016", $"p = {HypothesisTest.WelchT(x, y).PValue:F3}")

[<Fact>]
let Numerics_Regression () =
    let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
    let y = [| 2.1; 3.9; 6.2; 7.8; 10.1; 12.0 |]
    let line = LinearRegression.Fit(x, y)
    let slope = line.ConfidenceIntervalForSlope(input = 0, confidence = 0.95)

    Assert.Equal("2.038 + 1.991 x", $"{line.Intercept:F3} + {line.Slopes[0]:F3} x")
    Assert.Equal("1.883 to 2.100", $"{slope.Lower:F3} to {slope.Upper:F3}")

    // any other curve, here a * exp(-b x), from a first guess at a and b
    let z = [| 5.0; 3.1; 1.8; 1.1; 0.7; 0.4 |]
    let f (x: float) (p: Vector<Dual>) = p[0] * exp (-p[1] * Dual.op_Implicit x)
    let curve = NonlinearRegression.Fit(x, z, f, initial = ReadOnlySpan [| 1.0; 1.0 |])
    Assert.Equal("5.018 exp(-0.501 x)", $"{curve.Parameters[0]:F3} exp(-{curve.Parameters[1]:F3} x)")

[<Fact>]
let Numerics_Distributions () =
    let normal = Normal.FromStandardDeviation(0.0, 1.0)

    Assert.Equal("0.9750", $"{normal.CumulativeProbability 1.96:F4}")
    Assert.Equal("1.9600", $"{normal.Quantile 0.975:F4}")
    Assert.Equal("0.2461", $"{Binomial(10, 0.5).Probability 5:F4}")
    Assert.Equal(1000, normal.Sample(PhiloxRandom(seed = 1L), count = 1000).Length)

[<Fact>]
let GaussianProcesses_Fit () =
    let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0; 6.0; 7.0 |]
    let y = [| 0.1; 0.9; 0.8; 0.2; -0.8; -0.9; -0.2; 0.7 |]
    let model = GaussianProcess(Rbf(lengthScale = 1.0, variance = 1.0), noiseVariance = 0.01)
    let prediction = model.Fit(x, y).Predict 2.5

    Assert.Equal("0.56 +- 0.12", $"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}")

[<Fact>]
let GaussianProcesses_Training () =
    let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0; 6.0; 7.0 |]
    let y = [| 0.1; 0.9; 0.8; 0.2; -0.8; -0.9; -0.2; 0.7 |]
    let range = Array.max x - Array.min x
    let variance = SampleStatistics.SampleVariance<float> y
    let mean = ConstantMean(SampleStatistics.Mean<float> y)
    let start (lengthScale: float) =
        GaussianProcess(Rbf(lengthScale, variance), noiseVariance = variance / 10.0, mean = mean)

    let trainer = GaussianProcessTrainer(Bfgs<float>(tolerance = 1e-5, maxIterations = 100))
    let starts = [| start (range / 50.0); start (range / 10.0); start (range / 2.0) |]
    let prediction = trainer.Train(x, y, starts).Posterior.Predict 2.5

    Assert.Equal("0.57 +- 0.08", $"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}")

[<Fact>]
let GaussianProcesses_Kernels () =
    // z = sin(x) + y / 2
    let points = [| 0.0, 0.0; 1.0, 2.0; 2.0, 1.0; 3.0, 3.0; 4.0, 0.0; 5.0, 2.0; 6.0, 1.0 |]
    let rows = points |> Array.map (fun (x, y) -> [| x; y |])
    let inputs = Matrix<float>.From rows
    let z = [| 0.00; 1.84; 1.41; 1.64; -0.76; 0.04; 0.22 |]

    let kernel =
        Rbf(lengthScale = 1.5, variance = 1.0).On(0)
        + Linear(slopeVariance = 1.0, interceptVariance = 1.0, center = 0.0).On(1)
    let posterior = GaussianProcess(kernel, noiseVariance = 1e-4).Fit(inputs, z)

    Assert.Equal("1.59", $"{posterior.Predict(ReadOnlySpan [| 2.5; 2.0 |]).Mean:F2}")

[<Fact>]
let BayesianOptimization_Search () =
    let f x y = (x - 1.0) ** 2.0 + (y + 2.0) ** 2.0
    let lower, upper = [| -5.0; -5.0 |], [| 5.0; 5.0 |]
    let search = BayesianOptimizer(lower, upper, Goal.Minimize, Random 1)
    for _ in 1..20 do
        let next = search.Suggest().X
        search.Observe(next, score = f next[0] next[1])

    Assert.Equal("1.0, -2.0", $"{search.Best.X[0]:F1}, {search.Best.X[1]:F1}")

/// Saves a plot as the README does, but to a file that is gone afterwards.
let saved (save: string -> unit) =
    let path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid()}.svg")
    try
        save path
        File.ReadAllText path
    finally
        File.Delete path

[<Fact>]
let Plots_Functions () =
    let plot = Plot(Title = "Sine and cosine", XLabel = "x", YLabel = "y")
    plot.Function(sin, 0.0, 2.0 * Math.PI, label = "sin(x)")
    plot.Function(cos, 0.0, 2.0 * Math.PI, label = "cos(x)")

    Assert.Contains("Sine and cosine", saved plot.Save)

[<Fact>]
let Plots_Data () =
    let x = [| 0.0; 1.0; 2.0; 3.0; 4.0; 5.0 |]
    let y = [| 0.1; 0.9; 4.2; 8.8; 16.1; 24.9 |]
    let plot = Plot()
    plot.Scatter(x, y, label = "Data")
    plot.Function((fun t -> t * t), 0.0, 5.0, label = "x^2", color = PlotColor.Rust)

    Assert.Contains("x^2", saved plot.Save)

[<Fact>]
let Plots_FunctionOfTwoVariables () =
    let f x y = exp (-x * x - 2.0 * y * y)
    let map = Plot(EqualScales = true)
    map.HeatMap(f, (-2.0, 2.0), (-2.0, 2.0))
    map.Contours(f, (-2.0, 2.0), (-2.0, 2.0))
    map.VectorField((fun x y -> (-2.0 * x * f x y, -4.0 * y * f x y)), (-2.0, 2.0), (-2.0, 2.0), PlotColor.White)

    // the arrows are the only white lines
    let svg = saved (fun path -> map.Save(path, width = 640, height = 560))
    Assert.Contains($"stroke=\"{PlotColor.White}\"", svg)

[<Fact>]
let Data_Csv () =
    use file = new StringReader("x,y\n1,0.5\n2,\n3,1.5\n")
    let points = Csv.Read(file, fun row -> {| X = row.Int "x"; Y = row.DoubleOrNull "y" |}) |> Seq.toList

    Assert.Equal(3, points.Length)
    Assert.Equal(1, points |> List.filter (fun p -> not p.Y.HasValue) |> List.length)
