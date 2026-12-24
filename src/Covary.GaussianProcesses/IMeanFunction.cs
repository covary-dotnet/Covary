namespace Covary.GaussianProcesses;

/// <summary>
/// The prior mean $m(x)$, the value that you expect at $x$ before any observation. Its values must stay fixed during
/// fitting, training and prediction.
/// </summary>
public interface IMeanFunction
{
    /// <summary>
    /// How many inputs the mean reads, or null if it can read any number. Points with another number are an error, so
    /// that none is ignored in silence. A mean that reads more than <c>x[0]</c> must override this.
    /// </summary>
    int? InputCount => 1;

    /// <summary>The mean at a point, which has one value for each input.</summary>
    double At(ReadOnlySpan<double> x);
}
