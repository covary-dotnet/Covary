namespace Covary.GaussianProcesses;

/// <summary>
/// The curve of a kernel as a state that moves along x, whose first number is the curve itself. Once the state is known
/// at a point, the curve before it says nothing more about the curve after it.
/// </summary>
internal abstract class StateSpace
{
    /// <summary>How many numbers the state has.</summary>
    public abstract int Size { get; }

    /// <summary>The covariance of the state before any observation, the same at every x.</summary>
    public abstract StateMatrix Prior { get; }

    /// <summary>A step of dx takes the state to F * state + noise, and Q is the covariance of that noise.</summary>
    public abstract (StateMatrix F, StateMatrix Q) Step(double dx);

    /// <summary>
    /// Adds what a step gives to the derivative of the score by each log setting, in the order of the kernel. byF and
    /// byQ are its derivatives by the entries of F and Q.
    /// </summary>
    public abstract void AddGradient(
        double dx, in StateMatrix q, in StateMatrix byF, in StateMatrix byQ, Span<double> gradient);
}
