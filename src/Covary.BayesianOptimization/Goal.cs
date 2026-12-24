namespace Covary.BayesianOptimization;

/// <summary>Whether a good score is a high one, such as a taste, or a low one, such as a cost.</summary>
public enum Goal
{
    /// <summary>Look for the highest score, such as a taste.</summary>
    Maximize,

    /// <summary>Look for the lowest score, such as a cost.</summary>
    Minimize
}
