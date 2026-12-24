using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses;

/// <summary>
/// The model that training chose, its posterior for the same observations, and how the optimiser ended.
/// </summary>
/// <param name="Model">The model with the settings that training chose.</param>
/// <param name="Posterior">The posterior of that model for the same observations.</param>
/// <param name="Optimization">Where the optimiser stopped, and why.</param>
public sealed record TrainingResult(
    GaussianProcess Model,
    Posterior Posterior,
    OptimizationResult<double> Optimization)
{
    /// <summary>
    /// True if the optimiser reported Converged. For Bfgs, that means a gradient close to 0. This does not say that the
    /// settings suit the data.
    /// </summary>
    public bool Converged => Optimization.Reason == TerminationReason.Converged;
}
