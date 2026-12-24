using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// The distributions that the shared rules are tested on, with ordinary and extreme settings. DistributionTests has the
/// rules.
/// </summary>
internal static class HardDistributions
{
    public static readonly IContinuousDistribution[] Continuous =
    [
        Normal.FromVariance(0, 1), Normal.FromVariance(1000, 0.01),
        Normal.FromVariance(-5, 1e20), Normal.FromVariance(0, 1e-20),
        new Uniform(-2, 7), new Uniform(1000, 1001),
        new Triangular(2, 3, 8), new Triangular(0, 0, 1), new Triangular(1000, 1000, 1001),
        new Triangular(-1, 1000, 1000), new Triangular(-1e10, 1, 1.001),
        new Exponential(3), new Exponential(1e-100),
        new Gamma(0.001, 2), new Gamma(0.5, 2), new Gamma(7.5, 2), new Gamma(1e5, 1e-100),
        new Gamma(7.5, 1e100),
        new LogNormal(Normal.FromVariance(0, 1)), new LogNormal(Normal.FromVariance(-50, 9)),
        new LogNormal(Normal.FromVariance(3, 1e-6)),
        new Weibull(0.2, 5), new Weibull(1, 1e-100), new Weibull(1, 1e100), new Weibull(2, 10), new Weibull(1000, 3),
        new Pareto(0.5, 2), new Pareto(1, 2), new Pareto(1.5, 1e-100), new Pareto(5, 1000),
        new InverseGaussian(1, 1), new InverseGaussian(1e10, 5e10), new InverseGaussian(3, 1e5),
        new InverseGaussian(1, 0.01),
        new Laplace(0, 1), new Laplace(1000, 0.1), new Laplace(-5, 1e10),
        new Logistic(0, 1), new Logistic(1000, 0.1), new Logistic(-5, 1e10),
        new Cauchy(0, 1), new Cauchy(1000, 0.1), new Cauchy(-5, 1e10),
        new ChiSquared(1), new ChiSquared(3), new ChiSquared(1000),
        new Beta(0.01, 0.01), new Beta(0.5, 0.5), new Beta(2, 5), new Beta(0.001, 1000), new Beta(1e5, 1e5),
        new FisherF(1, 1), new FisherF(5, 2), new FisherF(3, 2.5), new FisherF(3, 4), new FisherF(3, 16),
        new FisherF(1e6, 10), new FisherF(5, 1e6), new FisherF(0.01, 16),
        new StudentT(1), new StudentT(2), new StudentT(3), new StudentT(3.5), new StudentT(30), new StudentT(10_000),
        new StudentT(1e10), new StudentT(4, 1000, 0.1), new StudentT(1.5, -5, 1e10),
        new GeneralizedExtremeValue(0, 1, 0), new GeneralizedExtremeValue(1000, 0.1, 0.2),
        new GeneralizedExtremeValue(-5, 1e10, -0.3), new GeneralizedExtremeValue(0, 1, 1e-9),
        new GeneralizedExtremeValue(0, 1, 0.5), new GeneralizedExtremeValue(0, 1, 1.5),
        new GeneralizedExtremeValue(0, 1, -1), new GeneralizedExtremeValue(0, 1, -1.5),
        new GeneralizedPareto(0, 1, 0), new GeneralizedPareto(1000, 0.1, 0.2),
        new GeneralizedPareto(-5, 1e10, -0.3), new GeneralizedPareto(0, 1, -1e-9),
        new GeneralizedPareto(0, 1, 0.5), new GeneralizedPareto(0, 1, 1.5),
        new GeneralizedPareto(0, 1, -1), new GeneralizedPareto(0, 1, -1.5),
        new NormalMixture([0.25, 0.75], [Normal.FromVariance(-5, 1), Normal.FromVariance(3, 0.01)]),
        new NormalMixture([0.5, 0.5], [Normal.FromVariance(0, 1), Normal.FromVariance(0, 1e4)]),
        new RaisedCosine(0, 1), new RaisedCosine(1000, 0.1), new RaisedCosine(-5, 1e10)
    ];

    public static readonly object[] WholeNumbers =
    [
        new Bernoulli(0), new Bernoulli(0.3), new Bernoulli(1e-20), new Bernoulli(1),
        new Categorical([1]), new Categorical([0.2, 0.5, 0.3]), new Categorical([0, 1e-20, 0, 3, 1e10, 0]),
        new DiscreteUniform(1, 6), new DiscreteUniform(-7, -7), new DiscreteUniform(-100, 100),
        new Binomial(0, 0.3), new Binomial(10, 0), new Binomial(10, 1),
        new Binomial(3, 0.5), new Binomial(1000, 0.001), new Binomial(1000, 0.7),
        new Binomial(1_000_000, 0.3), new Binomial(2_000_000_000, 1e-9),
        new BetaBinomial(10, new Beta(8, 4)), new BetaBinomial(300, new Beta(0.1, 0.2)),
        new BetaBinomial(200, new Beta(1e6, 1e4)), new BetaBinomial(0, new Beta(1, 1)),
        Geometric.CountingTrials(1), Geometric.CountingTrials(0.3), Geometric.CountingTrials(1e-3),
        NegativeBinomial.CountingFailures(3, 0.2), NegativeBinomial.CountingFailures(0.5, 0.1),
        NegativeBinomial.CountingFailures(1e6, 0.999), NegativeBinomial.CountingFailures(5, 1),
        new Hypergeometric(52, 4, 5), new Hypergeometric(7, 4, 5), new Hypergeometric(10, 10, 3),
        new Hypergeometric(1, 1, 1), new Hypergeometric(1000, 300, 900), new Hypergeometric(3000, 1500, 20),
        new Poisson(0), new Poisson(1e-10), new Poisson(3), new Poisson(1000)
    ];

    public static IEnumerable<object> All => Continuous.Concat<object>(WholeNumbers);
}
