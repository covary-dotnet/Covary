using Covary.Numerics.Distributions;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// How large a difference is, without units, so that studies that measured in different ways can be compared. A p-value
/// does not say that, because with enough values even a tiny difference has a small one.
/// </summary>
/// <param name="Value">The effect size in the samples.</param>
/// <param name="Interval">A confidence interval for the effect size in the populations.</param>
/// <remarks>
/// Three others follow from the Statistic of a <see cref="HypothesisTest"/>. Eta squared is $\eta^2 = Fa / (Fa + b)$,
/// for the $F$ of OneWayAnova with $a$ and $b$ degrees of freedom. Cramer's $V$ is $\sqrt{\chi^2 / (n (k - 1))}$, for a
/// table of $n$ counts whose shorter side is $k$. The rank-biserial correlation is $2U / (n_1 n_2) - 1$, for the $U$ of
/// MannWhitney.
/// </remarks>
public readonly record struct EffectSize(double Value, ConfidenceInterval Interval)
{
    /// <summary>
    /// Cohen's $d = (\bar{x}_1 - \bar{x}_2) / s$ for two independent groups: the first mean minus the second, in
    /// standard deviations of one value, where $s$ is estimated from both groups together. Each group needs at least
    /// two values.
    /// </summary>
    /// <remarks>
    /// It assumes that both populations are normal with the same variance. If readers know the units, the difference
    /// itself says more, and needs no equal variances: <see cref="ConfidenceInterval.ForDifferenceOfMeans"/>.
    /// <para>
    /// The interval is approximate: for two groups of 3, a 95% interval contains the true $d$ in about 92% of samples.
    /// With few values $d$ is also too far from 0 on average. Hedges' $g$ is $d\,(1 - 3 / (4(n_1 + n_2) - 9))$, which
    /// is 4% less for two groups of 10.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// Neither group varies: both standard deviations are at most 1e-15 of the mean of the group. Or $d$ is above about
    /// $10^{154}$, and its square is too large for a double.
    /// </exception>
    public static EffectSize CohensD(ReadOnlySpan<double> first, ReadOnlySpan<double> second, double confidence)
    {
        CheckInsideZeroToOne(confidence, nameof(confidence));

        // d = difference / deviation, and t = difference / (deviation * root(1 / n1 + 1 / n2))
        var variance = 1.0 / first.Length + 1.0 / second.Length;
        var d = HypothesisTest.PooledT(first, second).Statistic * Math.Sqrt(variance);

        // in deviations, the difference between the means has that variance. The deviation is an estimate too, with a
        // relative variance of about 1 / (2 * (n1 + n2)), which moves d by the same share (Hedges and Olkin, 1985)
        var standardError = Math.Sqrt(variance + d * d / (2.0 * (first.Length + second.Length)));
        var margin = Normal.Standard.Quantile((1 + confidence) / 2) * standardError;
        if (!double.IsFinite(margin))
            throw new CalculationException("first and second vary too little to say how far apart they are");

        return new EffectSize(d, new ConfidenceInterval(d - margin, d + margin, confidence));
    }
}
