using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// A Bayesian model as something that can be played out: draw the unknowns from the prior, and data from them.
/// <see cref="Calibration"/> then asks a sampler for the unknowns back.
/// </summary>
/// <param name="Unknowns">A name for each, for the report.</param>
/// <param name="DrawUnknowns">One draw from the prior.</param>
/// <param name="DrawData">Data for these unknowns.</param>
/// <param name="LogLikelihood">The log of how likely the data are for these unknowns, up to a constant.</param>
internal sealed record Simulation<TData>(
    string Name,
    string[] Unknowns,
    Func<Random, Vector<double>> DrawUnknowns,
    Func<Vector<double>, Random, TData> DrawData,
    Func<Vector<double>, TData, double> LogLikelihood);
