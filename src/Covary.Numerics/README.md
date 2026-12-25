# Covary.Numerics

Maths and statistics for .NET 10 and 11.

Coming from Math.NET, NumPy or SciPy? See [what everything is called](https://github.com/covary-dotnet/Covary/blob/main/src/Covary.Numerics/ComingFrom.md).

See [how accurate the answers are](https://covary.org/library/accuracy/), measured against NIST's certified values and calculations with many more digits.

## Linear algebra

```csharp
using Covary.Numerics.LinearAlgebra;

var a = Matrix<double>.From([[2, 1], [1, 2]]);
Vector<double> b = [4, 5];

Console.WriteLine(a * b);                                        // [13, 14]
Console.WriteLine(Lu<double>.Factorize(a).Solve(b));             // [1, 2]
Console.WriteLine(SymmetricEigen<double>.Factorize(a).Values);   // [3, 1]
```

## Calculus

```csharp
using Covary.Numerics.Calculus;

Console.WriteLine($"{Derivative.At(Math.Sin, 0, largestStep: 1):F6}");             // 1.000000
Console.WriteLine($"{Integral.Between(x => Math.Exp(-x * x), 0, 1):F6}");          // 0.746824

// y' = -2y, y(0) = 1
var y = DifferentialEquation.SolveAdaptively((t, y) => -2 * y, initial: 1, range: (0, 1), tolerance: 1e-8);
Console.WriteLine($"{y.At(1):F6}");                        // 0.135335
```

## Roots and minima

```csharp
using Covary.Numerics.Algebra;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

Console.WriteLine($"{Root.Between(x => x * x - 2, 0, 2):F6}");   // 1.414214

// the Rosenbrock function, with its minimum at (1, 1)
double F(Vector<double> p) => Math.Pow(1 - p[0], 2) + 100 * Math.Pow(p[1] - p[0] * p[0], 2);

var search = new NelderMead<double>(initialStep: 0.5, tolerance: 1e-8, maxIterations: 1000);
var minimum = search.Minimize(F, [-1, 2]).Position;
Console.WriteLine($"{minimum[0]:F4}, {minimum[1]:F4}");    // 1.0000, 1.0000
```

## Statistics

```csharp
using Covary.Numerics.Statistics;

double[] x = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] y = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];

Console.WriteLine($"{x.Mean():F3} {x.SampleStandardDeviation():F3}");       // 5.713 0.960

var interval = ConfidenceInterval.ForMean(x, confidence: 0.95);
Console.WriteLine($"{interval.Lower:F2} to {interval.Upper:F2}");           // 4.91 to 6.51
Console.WriteLine($"p = {HypothesisTest.WelchT(x, y).PValue:F3}");          // p = 0.016
```

## Regression

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;

double[] x = [0, 1, 2, 3, 4, 5];
double[] y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.0];

var line = LinearRegression.Fit(x, y);
var slope = line.ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
Console.WriteLine($"{line.Intercept:F3} + {line.Slopes[0]:F3} x");          // 2.038 + 1.991 x
Console.WriteLine($"{slope.Lower:F3} to {slope.Upper:F3}");                 // 1.883 to 2.100

// any other curve, here a * exp(-b x), from a first guess at a and b
double[] z = [5.0, 3.1, 1.8, 1.1, 0.7, 0.4];
var curve = NonlinearRegression.Fit(x, z, (x, p) => p[0] * Dual.Exp(-p[1] * x), initial: [1, 1]);
Console.WriteLine($"{curve.Parameters[0]:F3} exp(-{curve.Parameters[1]:F3} x)");   // 5.018 exp(-0.501 x)
```

## Distributions

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.Sampling;

var normal = Normal.FromStandardDeviation(0, 1);
Console.WriteLine($"{normal.CumulativeProbability(1.96):F4}");              // 0.9750
Console.WriteLine($"{normal.Quantile(0.975):F4}");                          // 1.9600
Console.WriteLine($"{new Binomial(10, 0.5).Probability(5):F4}");            // 0.2461

double[] sample = normal.Sample(new PhiloxRandom(seed: 1), count: 1000);
```

Consecutive seeds passed to `System.Random` can produce related first draws,
which can make repeated simulations look less variable than they are. For
reproducible repeats, keep one `PhiloxRandom` seed and give each repeat its own
stream, for example `new PhiloxRandom(seed: 1, stream: runIndex)`.

## What is in it

| Namespace | Contents |
| --- | --- |
| `Algebra` | Roots of equations and systems, polynomials |
| `Arithmetic` | Fractions, primes, divisors, combinations |
| `Calculus` | Derivatives, integrals, differential equations, automatic differentiation |
| `Distributions` | Densities, probabilities, quantiles, sampling and fitting |
| `Interpolation` | Splines, polynomials, surfaces on a grid or through scattered points |
| `LinearAlgebra` | Dense, sparse and banded matrices, LU, QR, Cholesky, SVD, eigenvalues, iterative solvers |
| `Optimization` | Minimisers with and without gradients, linear, integer and quadratic programs |
| `Regression` | Linear, nonlinear, logistic, Poisson, mixed-effects and Bayesian linear |
| `Sampling` | Reproducible random numbers, Halton points, MCMC with Metropolis and NUTS |
| `Signals` | Fourier, cosine and sine transforms, filters, convolution, correlation |
| `SpecialFunctions` | Gamma, beta, error, Bessel, Airy, zeta, elliptic and more |
| `Statistics` | Summaries, confidence intervals, hypothesis tests, bootstrap, principal components |
| `TimeSeries` | Exponential smoothing, Kalman filter and smoother |

.NET has a `Vector<T>` of its own in `System.Numerics`. If a file uses both, add `using Vector = Covary.Numerics.LinearAlgebra.Vector<double>;`.
