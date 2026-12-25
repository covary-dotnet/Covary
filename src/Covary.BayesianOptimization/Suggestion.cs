using Covary.Numerics.LinearAlgebra;

namespace Covary.BayesianOptimization;

/// <summary>What to try next, and how much better than the best so far it is expected to be.</summary>
/// <param name="X">The inputs to try.</param>
/// <param name="ExpectedImprovement">
/// The expected gain over the best so far, in the units of the score. Stop when that is too little for you, as in
/// <c>if (next.ExpectedImprovement &lt; 0.01) break;</c>. It is null for the first tries, which are spread evenly, and
/// until two scores differ. Null is not below 0.01, so the search goes on.
/// </param>
/// <remarks>
/// The expected improvement is the average gain, where a worse score counts as 0. The best so far is that of the
/// model, so a noisy score that was lucky does not count in full. A small gain does not prove that the best is found:
/// the model can miss a narrow peak between the tries, and the gain can grow again after the next score. With noisy
/// scores it falls slowly, so limit the number of tries too.
/// </remarks>
public sealed record Suggestion(Vector<double> X, double? ExpectedImprovement);
