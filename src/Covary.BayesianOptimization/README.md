# Covary.BayesianOptimization

Bayesian optimisation for .NET 10 and 11. It finds the minimum or maximum of a function that is expensive to evaluate, in few evaluations.

```csharp
using Covary.BayesianOptimization;

static double F(double x, double y) => Math.Pow(x - 1, 2) + Math.Pow(y + 2, 2);

var search = new BayesianOptimizer(lower: [-5, -5], upper: [5, 5], Goal.Minimize, new Random(1));
for (var i = 0; i < 20; i++)
{
    var next = search.Suggest().X;
    search.Observe(next, score: F(next[0], next[1]));
}

Console.WriteLine($"{search.Best.X[0]:F1}, {search.Best.X[1]:F1}");   // 1.0, -2.0
```

- `Suggest` fits a Gaussian process to the scores so far, and returns the point `X` with the largest `ExpectedImprovement`.
- `Observe` takes any point, not only a suggested one. `ObserveFailure` marks a point that has no score.
- `Predict` gives the expected score at a point, and its uncertainty.

It suits 1 to about 6 continuous inputs, and up to about 200 evaluations. For a cheap function, use an optimiser from Covary.Numerics.
