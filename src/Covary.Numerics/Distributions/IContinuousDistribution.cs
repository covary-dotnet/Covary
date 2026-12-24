namespace Covary.Numerics.Distributions;

/// <summary>
/// A probability distribution of one value on a continuous scale, for a method that takes any of them, such as a test
/// of a fit. Write your own by giving these ten answers. No more will be added.
/// </summary>
/// <remarks>
/// Take any $x$. Outside the range the density is 0, its log is $-\infty$, and the cumulative probability is 0 or 1.
/// <c>Quantile(0)</c> and <c>Quantile(1)</c> are the ends of the range, and throw an ArgumentOutOfRangeException if
/// that end is infinite.
/// <para>
/// A <see cref="Cauchy"/> has no mean, nor has a <see cref="StudentT"/> with 1 degree of freedom, so the answer is NaN.
/// A <see cref="Pareto"/> can have a mean that is infinite. A <see cref="Normal"/> with a variance of 0 has no density,
/// so Density and LogDensity throw a CalculationException.
/// </para>
/// <para>
/// If yours has no formula for the quantile, use Root.Between on the cumulative probability. For the mean and the
/// variance, use Integral.Between once, in the constructor.
/// </para>
/// </remarks>
public interface IContinuousDistribution
{
    /// <summary>The expected value of a draw. NaN if there is none, and it can be infinite.</summary>
    double Mean { get; }

    /// <summary>The average squared distance from the mean. NaN without a finite mean, and can be infinite.</summary>
    double Variance { get; }

    /// <summary>The square root of the variance.</summary>
    double StandardDeviation { get; }

    /// <summary>The probability density function (PDF): probability per unit of $x$, so it can be above 1.</summary>
    double Density(double x);

    /// <summary>The log of the density, even where the density rounds to 0.</summary>
    double LogDensity(double x);

    /// <summary>The cumulative distribution function (CDF): the probability of $x$ or less.</summary>
    double CumulativeProbability(double x);

    /// <summary>
    /// The probability of more than $x$, where <c>1 - CumulativeProbability(x)</c> loses a small answer.
    /// </summary>
    double ProbabilityAbove(double x);

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it, or percentile.
    /// </summary>
    double Quantile(double probability);

    /// <summary>Draws one value.</summary>
    double Sample(Random random);

    /// <summary>Draws this many independent values.</summary>
    double[] Sample(Random random, int count);
}
