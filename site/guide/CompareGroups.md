# Compare two groups

Find out whether two groups differ by more than chance would explain. Two samples almost never have the same mean, even if they come from the same place.

## Look at them first

```csharp
using Covary.Numerics.Statistics;

double[] a = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] b = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];

Console.WriteLine($"{a.Mean():F3}, {a.SampleStandardDeviation():F3}");   // 5.713, 0.960
Console.WriteLine($"{b.Mean():F3}, {b.SampleStandardDeviation():F3}");   // 7.725, 1.745
```

```fsharp
open Covary.Numerics.Statistics

let a = [| 4.1; 5.0; 5.2; 5.6; 5.9; 6.3; 6.4; 7.2 |]
let b = [| 5.8; 6.6; 7.0; 7.1; 7.5; 7.9; 8.3; 11.6 |]
let mean (x: float[]) = SampleStatistics.Mean<double>(x)
let deviation (x: float[]) = SampleStatistics.SampleStandardDeviation<double>(x)

printfn $"{mean a:F3}, {deviation a:F3}"   // 5.713, 0.960
printfn $"{mean b:F3}, {deviation b:F3}"   // 7.725, 1.745
```

## Test the difference

`WelchT` is the one to use for two separate groups. It does not assume that they vary by the same amount.

```csharp
using Covary.Numerics.Statistics;

double[] a = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] b = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];

var test = HypothesisTest.WelchT(a, b);
var difference = ConfidenceInterval.ForDifferenceOfMeans(a, b, confidence: 0.95);
var effect = EffectSize.CohensD(a, b, confidence: 0.95);

Console.WriteLine($"p = {test.PValue:F3}");                                 // p = 0.016
Console.WriteLine($"{difference.Lower:F2} to {difference.Upper:F2}");       // -3.56 to -0.46
Console.WriteLine($"d = {effect.Value:F2}");                                // d = -1.43
```

```fsharp
open Covary.Numerics.Statistics

let a = [| 4.1; 5.0; 5.2; 5.6; 5.9; 6.3; 6.4; 7.2 |]
let b = [| 5.8; 6.6; 7.0; 7.1; 7.5; 7.9; 8.3; 11.6 |]

let test = HypothesisTest.WelchT(a, b)
let difference = ConfidenceInterval.ForDifferenceOfMeans(a, b, confidence = 0.95)
let effect = EffectSize.CohensD(a, b, confidence = 0.95)

printfn $"p = {test.PValue:F3}"                              // p = 0.016
printfn $"{difference.Lower:F2} to {difference.Upper:F2}"    // -3.56 to -0.46
printfn $"d = {effect.Value:F2}"                             // d = -1.43
```

Read the three together:

- **The p-value** is how often chance alone would give a difference at least this large, if the means were equal. Here that is about 1.6% of the time.
- **The confidence interval** says how large the difference may be. Intervals made this way contain the true difference 95% of the time. This one is for the mean of `a` minus the mean of `b`, so `b` is probably higher, by between 0.46 and 3.56.
- **Cohen's d** gives the difference in standard deviations, so you can compare it with other studies. It assumes that both groups vary by about the same amount, so trust it less when they do not.

A small p-value does not mean that the difference is large, or that it matters. A large one does not show that the groups are the same: there may be too little data to tell.

## When another test fits better

| Your data | Test |
| --- | --- |
| Two measurements of each thing, such as before and after | `PairedT` |
| Outliers, or a shape far from a bell curve, in a small sample | `MannWhitney` |
| Three groups or more | `WelchAnova`, then `GamesHowell` |
| Counts in categories | `ChiSquaredIndependence` |

`MannWhitney` asks another question: whether the values of one group tend to be larger, and not whether the means differ.

They are all in [`HypothesisTest`](/library/numerics/statistics/hypothesis-test/). Choose one before you look at the results. If you try several and keep the best p-value, it no longer means what it says.
