using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses;

/// <summary>What training made of one starting model: the score that it reached, or why it failed.</summary>
/// <param name="Optimization">
/// Where the optimiser stopped, or null if the start failed. Its Value is minus the log marginal likelihood, plus any
/// term of the optimiser's own, and the lowest wins.
/// </param>
/// <param name="Failure">Why the start was left out, or null if it was not.</param>
public sealed record TrainingStart(OptimizationResult<double>? Optimization, string? Failure);
