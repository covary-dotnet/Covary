using Covary.Numerics.LinearAlgebra;

namespace Covary.BayesianOptimization;

/// <summary>An experiment that has been run: its inputs, and the score they gave.</summary>
/// <param name="X">The inputs that were tried.</param>
/// <param name="Score">The score that they gave.</param>
public sealed record Trial(Vector<double> X, double Score);
