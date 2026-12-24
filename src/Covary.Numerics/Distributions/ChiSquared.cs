using Covary.Numerics.Calculus;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The sum of the squares of $k$ independent standard normals, $z_1^2 + \dots + z_k^2$, where $k$ is the degrees of
/// freedom. It measures how far a set of results is from what was expected, with every distance counted in standard
/// deviations.
/// </summary>
/// <remarks>Its square root has a chi distribution. For probabilities, about 12 digits are right.</remarks>
public sealed record ChiSquared : IContinuousDistribution
{
    // the square of one standard normal has the density exp(-x / 2) / root(2 * pi * x)
    // which is a gamma with a shape of 1/2 and a rate of 1/2. Adding gammas with the same rate adds up their shapes
    private readonly Gamma _gamma;

    /// <param name="degreesOfFreedom">Above 0. For the variance of a sample of $n$ values it is $n - 1$.</param>
    public ChiSquared(double degreesOfFreedom)
    {
        CheckPositive(degreesOfFreedom, nameof(degreesOfFreedom));

        DegreesOfFreedom = degreesOfFreedom;
        _gamma = new Gamma(shape: degreesOfFreedom / 2, rate: 0.5);
    }

    /// <summary>The degrees of freedom $k$. If it is whole, it is the number of squares that are added up.</summary>
    public double DegreesOfFreedom { get; }

    /// <summary>The mean, $k$.</summary>
    // each square has a mean of 1, because the variance of a standard normal is 1
    public double Mean => _gamma.Mean;

    /// <summary>The variance, $2k$.</summary>
    public double Variance => _gamma.Variance;
    public double StandardDeviation => _gamma.StandardDeviation;

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at 0 below 2
    /// degrees of freedom.
    /// </summary>
    public double Density(double x) => _gamma.Density(x);

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below 0.</summary>
    public double LogDensity(double x) => _gamma.LogDensity(x);

    /// <inheritdoc cref="Normal.LogDensity(Dual)" />
    public Dual LogDensity(Dual x) => _gamma.LogDensity(x);

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x) => _gamma.CumulativeProbability(x);

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x) => _gamma.ProbabilityAbove(x);

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. With 1 degree of
    /// freedom, <c>Quantile(0.95)</c> is 3.84, the square of the 1.96 of a standard normal.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability) => _gamma.Quantile(probability);

    public double Sample(Random random) => _gamma.Sample(random);

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);
}
