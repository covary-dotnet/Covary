# Covary.GaussianProcesses

Gaussian process regression for .NET 10 and 11.

See [how accurate the answers are](https://covary.org/library/accuracy/), measured against calculations with many more digits.

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;

double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
double[] y = [0.1, 0.9, 0.8, 0.2, -0.8, -0.9, -0.2, 0.7];

var model = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01);
var prediction = model.Fit(x, y).Predict(2.5);
Console.WriteLine($"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}");   // 0.56 +- 0.12
```

`Predict` is for the curve. `PredictObservation` is for a new observation, and adds the noise.

## Training

Find the length scale, variance and noise from the data. The best of several starts is kept:

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
double[] y = [0.1, 0.9, 0.8, 0.2, -0.8, -0.9, -0.2, 0.7];

var range = x.Max() - x.Min();
var variance = y.SampleVariance();
var mean = new ConstantMean(y.Mean());
GaussianProcess Start(double lengthScale) => new(new Rbf(lengthScale, variance), noiseVariance: variance / 10, mean);

var trainer = new GaussianProcessTrainer(new Bfgs<double>(tolerance: 1e-5, maxIterations: 100));
var result = trainer.Train(x, y, Start(range / 50), Start(range / 10), Start(range / 2));
var prediction = result.Posterior.Predict(2.5);
Console.WriteLine($"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}");   // 0.57 +- 0.08
```

The uncertainty takes the trained settings as exact, so with few observations it is too small.

## Kernels

`Rbf`, `Matern12`, `Matern32`, `Matern52`, `RationalQuadratic`, `Periodic` and `Linear`. Combine them with `+` and `*`, and use `On` to choose an input:

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

// z = sin(x) + y / 2
var inputs = Matrix<double>.From([[0, 0], [1, 2], [2, 1], [3, 3], [4, 0], [5, 2], [6, 1]]);
double[] z = [0.00, 1.84, 1.41, 1.64, -0.76, 0.04, 0.22];

var kernel = new Rbf(lengthScale: 1.5, variance: 1).On(0)
    + new Linear(slopeVariance: 1, interceptVariance: 1, center: 0).On(1);
var posterior = new GaussianProcess(kernel, noiseVariance: 1e-4).Fit(inputs, z);
Console.WriteLine($"{posterior.Predict([2.5, 2]).Mean:F2}");   // 1.59
```

The prior mean is 0 unless you pass another, such as a `ConstantMean`.
