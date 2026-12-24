using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The ratio of two estimates of the same variance, $F = s_1^2 / s_2^2$, from independent samples of normal values. It
/// is near 1, and a ratio far above 1 suggests that the variances are not the same. Also called Fisher's or Snedecor's
/// F.
/// </summary>
/// <remarks>
/// For probabilities, about 12 digits are right, 11 at a million degrees of freedom and 7 at $10^{16}$. Below 0.2
/// degrees, a small probability is only right to about 13 decimal places. If both are above two million, neither can be
/// above $2 \times 10^{20}$.
/// </remarks>
public sealed record FisherF : IContinuousDistribution
{
    // each estimate is a sum of squares, a ChiSquared, divided by its degrees of freedom
    // the share of the top sum in the two sums together is a Beta, which gives the probabilities
    private readonly Beta _share;

    /// <param name="numeratorDegrees">The degrees of freedom of the variance on top. Must be above 0.</param>
    /// <param name="denominatorDegrees">The degrees of freedom of the variance below. Must be above 0.</param>
    public FisherF(double numeratorDegrees, double denominatorDegrees)
    {
        CheckPositive(numeratorDegrees, nameof(numeratorDegrees));
        CheckPositive(denominatorDegrees, nameof(denominatorDegrees));

        NumeratorDegrees = numeratorDegrees;
        DenominatorDegrees = denominatorDegrees;
        _share = new Beta(numeratorDegrees / 2, denominatorDegrees / 2);
    }

    /// <summary>The degrees of freedom of $s_1^2$, the estimate above the line.</summary>
    public double NumeratorDegrees { get; }

    /// <summary>The degrees of freedom of $s_2^2$, the estimate below the line.</summary>
    public double DenominatorDegrees { get; }

    /// <summary>
    /// The mean, $d / (d - 2)$ for $d$ degrees of freedom below, which is above 1. Infinite up to $d = 2$, because the
    /// variance there is too often near 0.
    /// </summary>
    public double Mean => DenominatorDegrees > 2
        ? DenominatorDegrees / (DenominatorDegrees - 2)
        : double.PositiveInfinity;

    /// <summary>
    /// The variance, $2d^2 (n + d - 2) / (n (d - 2)^2 (d - 4))$ for $n$ degrees of freedom on top and $d$ below.
    /// Infinite up to $d = 4$, or NaN up to 2, where there is no finite mean.
    /// </summary>
    public double Variance => DenominatorDegrees switch
    {
        > 4 => 2 * Mean * Mean * (NumeratorDegrees + DenominatorDegrees - 2) /
            (NumeratorDegrees * (DenominatorDegrees - 4)),
        > 2 => double.PositiveInfinity,
        _ => double.NaN
    };

    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>
    /// The probability density function: probability per unit of $x$, so it can be above 1. It is infinite at 0 for
    /// fewer than 2 degrees of freedom on top.
    /// </summary>
    public double Density(double x)
    {
        // when x moves by a little, the share moves by share * (1 - share) / x times that
        // so the density is the one of the share times share * (1 - share) / x
        return Math.Exp(LogDensity(x));
    }

    /// <summary>The log of the density, even where the density rounds to 0. It is minus infinity below 0.</summary>
    public double LogDensity(double x)
    {
        if (x < 0) return double.NegativeInfinity;

        // near 0 the density goes as x^(n / 2 - 1), for n degrees of freedom on top. For n = 2 it starts at 1
        if (x == 0) return Math.Log(Math.Pow(0, NumeratorDegrees / 2 - 1));

        var (share, oneMinusShare) = ShareAt(x);

        return BetaFunction.LogDensityTimesBothSides(_share.A, _share.B, share, oneMinusShare) - Math.Log(x);
    }

    /// <summary>The cumulative distribution function: the probability of $x$ or less.</summary>
    public double CumulativeProbability(double x)
    {
        if (x <= 0) return 0;

        var (share, oneMinusShare) = ShareAt(x);

        return BetaFunction.Regularized(_share.A, _share.B, share, oneMinusShare);
    }

    /// <summary>The probability of more than $x$.</summary>
    public double ProbabilityAbove(double x)
    {
        if (x <= 0) return 1;

        var (share, oneMinusShare) = ShareAt(x);

        return BetaFunction.Regularized(_share.B, _share.A, oneMinusShare, share);
    }

    /// <summary>
    /// The inverse of the cumulative distribution function: the $x$ with this probability below it. With 3 and 16
    /// degrees of freedom, <c>Quantile(0.95)</c> is 3.24: a ratio above 3.24 comes up only 5% of the time.
    /// </summary>
    /// <param name="probability">At least 0 and below 1, because there is no largest value.</param>
    public double Quantile(double probability)
    {
        CheckFromZeroToBelowOne(probability, nameof(probability));

        // the odds of the share are top / bottom
        return Beta.QuantileOdds(_share.A, _share.B, probability, 1 - probability)
            * (DenominatorDegrees / NumeratorDegrees);
    }

    public double Sample(Random random)
    {
        // the ratio of the two sums of squares, each divided by its degrees of freedom. Both sums are gammas with the
        // same rate, which cancels. Logs keep a sum that is too close to 0 for a double
        var logTop = Gamma.LogSample(random, _share.A);
        var logBottom = Gamma.LogSample(random, _share.B);

        return Math.Exp(logTop - logBottom) * (DenominatorDegrees / NumeratorDegrees);
    }

    public double[] Sample(Random random, int count) => RandomValues.Take(random, count, Sample);

    /// <summary>The share of the top sum when the ratio is x, and 1 minus it, both with all their digits.</summary>
    private (double Share, double OneMinusShare) ShareAt(double x)
    {
        if (double.IsPositiveInfinity(x)) return (1, 0);

        // top / bottom = x * n / m, for n degrees of freedom on top and m below
        // share = top / (top + bottom) = x / (x + m / n), which cannot overflow, as bottom / top can for an x near 0
        var ratio = DenominatorDegrees / NumeratorDegrees;

        return (x / (x + ratio), ratio / (x + ratio));
    }
}
