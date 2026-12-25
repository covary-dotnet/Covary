using Covary.Numerics.Distributions;

namespace Covary.Site.Docs.Accuracy;

public sealed partial class AccuracyChecks
{
    private IEnumerable<AccuracyCheck> CheckDistributions()
    {
        yield return CompareWithArb(
            "Distributions",
            "Normal: probabilities and quantiles",
            "From 37 standard deviations below the mean to 8 above it.",
            [
                .. Check(
                    "Normal.CumulativeProbability",
                    a => Normal.FromStandardDeviation(0, 1).CumulativeProbability(a[0])),
                .. Check("Normal.Quantile", a => Normal.FromStandardDeviation(0, 1).Quantile(a[0])),
            ]);
        yield return CompareWithArb(
            "Distributions",
            "Student t, chi-squared, F, gamma and beta: probabilities or quantiles",
            "Up to 1,000 degrees of freedom for t and chi-squared, 50 and 2,000 for F, and shapes up to 10,000 for " +
            "gamma and 1,000 for beta.",
            [
                .. Check("StudentT.CumulativeProbability", a => new StudentT(a[0]).CumulativeProbability(a[1])),
                .. Check("StudentT.Quantile", a => new StudentT(a[0]).Quantile(a[1])),
                .. Check("ChiSquared.ProbabilityAbove", a => new ChiSquared(a[0]).ProbabilityAbove(a[1])),
                .. Check("FisherF.ProbabilityAbove", a => new FisherF(a[0], a[1]).ProbabilityAbove(a[2])),
                .. Check("Gamma.Quantile", a => new Gamma(a[0], 1).Quantile(a[1])),
                .. Check("Beta.Quantile", a => new Beta(a[0], a[1]).Quantile(a[2])),
            ]);
        yield return CompareWithArb(
            "Distributions",
            "Counts: binomial, Poisson and hypergeometric",
            "Up to 100,000 flips, a Poisson mean of 10,000, and a population of 1,000,000. Each count is within " +
            "about 6 standard deviations of the mean.",
            [
                .. Check("Binomial.Probability", a => new Binomial((int)a[0], a[1]).Probability((int)a[2])),
                .. Check(
                    "Binomial.CumulativeProbability",
                    a => new Binomial((int)a[0], a[1]).CumulativeProbability((int)a[2])),
                .. Check("Poisson.Probability", a => new Poisson(a[0]).Probability((int)a[1])),
                .. Check("Poisson.CumulativeProbability", a => new Poisson(a[0]).CumulativeProbability((int)a[1])),
                .. Check(
                    "Hypergeometric.Probability",
                    a => new Hypergeometric((int)a[0], (int)a[1], (int)a[2]).Probability((int)a[3])),
            ]);
    }
}
