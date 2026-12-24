namespace Covary.GaussianProcesses;

/// <summary>The mean and variance of a function value, or of a new observation, at one point.</summary>
/// <param name="Mean">The expected value, in the units of $y$.</param>
/// <param name="Variance">How uncertain it is, in the units of $y$ squared.</param>
public readonly record struct Prediction(double Mean, double Variance)
{
    /// <summary>The square root of the variance, in the units of $y$.</summary>
    public double StandardDeviation => Math.Sqrt(Variance);
}
