# Work with probability

Find how likely a value is, or draw random ones. Every distribution of a single number answers the same questions in the same way.

## Probabilities and quantiles

```csharp
using Covary.Numerics.Distributions;

var normal = Normal.FromStandardDeviation(mean: 0, standardDeviation: 1);

Console.WriteLine($"{normal.CumulativeProbability(1.96):F4}");   // 0.9750
Console.WriteLine($"{normal.ProbabilityAbove(1.96):F4}");        // 0.0250
Console.WriteLine($"{normal.Quantile(0.975):F4}");               // 1.9600
```

```fsharp
open Covary.Numerics.Distributions

let normal = Normal.FromStandardDeviation(mean = 0, standardDeviation = 1)

printfn $"{normal.CumulativeProbability(1.96):F4}"   // 0.9750
printfn $"{normal.ProbabilityAbove(1.96):F4}"        // 0.0250
printfn $"{normal.Quantile(0.975):F4}"               // 1.9600
```

`Quantile` goes the other way from `CumulativeProbability`. Far out in the tail, use `ProbabilityAbove` and not 1 minus the cumulative probability, which rounds to 0.

A normal distribution can be given by its variance or by its standard deviation, and it is easy to mix them up. So there are two methods, `FromVariance` and `FromStandardDeviation`.

## Counts

For whole numbers, `Probability` gives the chance of one exact value. This is 10 tosses of a fair coin:

```csharp
using Covary.Numerics.Distributions;

var heads = new Binomial(trials: 10, successProbability: 0.5);

Console.WriteLine($"{heads.Probability(5):F4}");             // 0.2461
Console.WriteLine($"{heads.CumulativeProbability(3):F4}");   // 0.1719
Console.WriteLine($"{heads.ProbabilityAbove(7):F4}");        // 0.0547
```

```fsharp
open Covary.Numerics.Distributions

let heads = Binomial(trials = 10, successProbability = 0.5)

printfn $"{heads.Probability(5):F4}"             // 0.2461
printfn $"{heads.CumulativeProbability(3):F4}"   // 0.1719
printfn $"{heads.ProbabilityAbove(7):F4}"        // 0.0547
```

`CumulativeProbability(3)` includes 3, and `ProbabilityAbove(7)` starts at 8.

## Random values

Give `Sample` a source of random numbers with a seed, and the same program gives the same values each time. The random numbers of `PhiloxRandom` are the same on every computer and in every version of .NET, so the sample is too, except perhaps in its last digits.

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

var normal = Normal.FromStandardDeviation(mean: 10, standardDeviation: 2);
double[] sample = normal.Sample(new PhiloxRandom(seed: 1), count: 1000);

var fitted = Normal.Fit(sample);
Console.WriteLine($"{fitted.Mean:F1}, {fitted.StandardDeviation:F1}");   // 9.9, 2.0
```

```fsharp
open Covary.Numerics.Distributions
open Covary.Numerics.Sampling

let normal = Normal.FromStandardDeviation(mean = 10, standardDeviation = 2)
let sample = normal.Sample(PhiloxRandom(seed = 1), count = 1000)

let fitted = Normal.Fit(sample)
printfn $"{fitted.Mean:F1}, {fitted.StandardDeviation:F1}"   // 9.9, 2.0
```

`Fit` estimates the distribution from the values. Many distributions have one, but not all. The [list of distributions](/library/numerics/distributions/) has the others, from Bernoulli to Wishart.
