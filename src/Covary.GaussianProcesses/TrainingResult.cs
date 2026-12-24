using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses;

/// <summary>
/// The model that training chose, its posterior for the same observations, and how the optimiser ended. Starts has an
/// entry for each starting model, in their order, and BestStart is the position of the one that won, counted from 0.
/// </summary>
public sealed record TrainingResult(
    GaussianProcess Model,
    Posterior Posterior,
    OptimizationResult<double> Optimization,
    IReadOnlyList<TrainingStart> Starts,
    int BestStart)
{
    /// <summary>
    /// True if the optimiser reported Converged. For Bfgs, that means a gradient close to 0. This does not say that the
    /// settings suit the data.
    /// </summary>
    public bool Converged => Optimization.Reason == TerminationReason.Converged;

    /// <inheritdoc cref="Posterior.FollowsReadings" />
    public bool FollowsReadings => Posterior.FollowsReadings;
}
