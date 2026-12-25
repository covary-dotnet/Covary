using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.TimeSeries;

/// <summary>Where a KalmanSmoother puts the state at one step, from the readings before and after it.</summary>
/// <param name="Mean">The expected state.</param>
/// <param name="Covariance">
/// How far the state may be from Mean. The roots of the diagonal are the standard deviations.
/// </param>
public sealed record SmoothedState(Vector<double> Mean, Matrix<double> Covariance);
