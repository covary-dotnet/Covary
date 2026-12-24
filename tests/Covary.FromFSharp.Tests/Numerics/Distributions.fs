module Covary.FromFSharp.Tests.Distributions

open System
open Xunit
open Covary.Numerics.Calculus
open Covary.Numerics.Distributions
open Covary.Numerics.LinearAlgebra

let identity = Matrix<float>.Identity 2
let values = [| 0.5; 1.2; 2.1; 0.9; 3.3; 1.7 |]

let continuous: IContinuousDistribution list =
    [ Beta(2.0, 3.0)
      Cauchy(median = 0.0, scale = 1.0)
      ChiSquared 3.0
      Exponential(rate = 2.0)
      FisherF(5.0, 10.0)
      Gamma(shape = 2.0, rate = 3.0)
      GeneralizedExtremeValue(0.0, 1.0, 0.1)
      GeneralizedPareto(threshold = 0.0, scale = 1.0, shape = 0.1)
      InverseGaussian(mean = 1.0, shape = 2.0)
      Laplace(0.0, 1.0)
      Logistic(0.0, 1.0)
      LogNormal(Normal.FromVariance(0.0, 1.0))
      Normal.FromStandardDeviation(mean = 0.0, standardDeviation = 1.0)
      Pareto(shape = 3.0, min = 1.0)
      StudentT 5.0
      StudentT(degreesOfFreedom = 5.0, median = 1.0, scale = 2.0)
      Triangular(0.0, 1.0, 3.0)
      Uniform(0.0, 1.0)
      Weibull(shape = 2.0, scale = 1.0) ]

[<Fact>]
let ContinuousDistributions_ThroughTheirInterface_AgreeWithThemselves () =
    for distribution in continuous do
        let x = distribution.Quantile 0.75

        Assert.Equal(0.75, distribution.CumulativeProbability x, 1e-9)
        Assert.Equal(0.25, distribution.ProbabilityAbove x, 1e-9)
        Assert.Equal(distribution.Density x, exp (distribution.LogDensity x), 1e-9)
        Assert.Equal(10, distribution.Sample(Random 1, count = 10).Length)
        Assert.True(Double.IsFinite(distribution.Sample(Random 1)))

/// Checks a distribution of whole numbers. They share no interface, so this lists the methods that 'D has to have, and
/// inline copies the calls for each distribution.
let inline checkCounts<'D
    when 'D: (member Probability: int -> float)
    and 'D: (member LogProbability: int -> float)
    and 'D: (member CumulativeProbability: int -> float)
    and 'D: (member ProbabilityAbove: int -> float)
    and 'D: (member Quantile: float -> int)
    and 'D: (member Sample: Random * int -> int[])>
    (distribution: 'D)
    =
    let value = distribution.Quantile 0.4

    Assert.Equal(distribution.Probability value, exp (distribution.LogProbability value), 1e-9)
    Assert.Equal(1.0, distribution.CumulativeProbability value + distribution.ProbabilityAbove value, 1e-9)
    Assert.InRange(distribution.CumulativeProbability value, 0.4, 1.0)
    Assert.Equal(10, distribution.Sample(Random 1, 10).Length)

/// The other Sample, for one draw. It is on its own because F# allows no two methods with one name in such a list.
let inline drawOne<'D when 'D: (member Sample: Random -> int)> (distribution: 'D) = distribution.Sample(Random 1)

[<Fact>]
let DistributionsOfWholeNumbers_AllAgreeWithThemselves () =
    let bernoulli = Bernoulli(successProbability = 0.3)
    let betaBinomial = BetaBinomial(10, Beta(2.0, 3.0))
    let binomial = Binomial(trials = 10, successProbability = 0.5)
    let categorical = Categorical(ReadOnlySpan [| 1.0; 2.0; 1.0 |])
    let die = DiscreteUniform(min = 1, max = 6)
    let geometric = Geometric.CountingTrials 0.25
    let hypergeometric = Hypergeometric(population = 50, successes = 5, sampleSize = 10)
    let negativeBinomial = NegativeBinomial.CountingFailures(successes = 3.0, successProbability = 0.5)
    let poisson = Poisson(mean = 4.0)

    checkCounts bernoulli
    checkCounts betaBinomial
    checkCounts binomial
    checkCounts categorical
    checkCounts die
    checkCounts geometric
    checkCounts hypergeometric
    checkCounts negativeBinomial
    checkCounts poisson

    Assert.InRange(drawOne bernoulli, 0, 1)
    Assert.InRange(drawOne betaBinomial, 0, 10)
    Assert.InRange(drawOne binomial, 0, 10)
    Assert.InRange(drawOne categorical, 0, 2)
    Assert.InRange(drawOne die, 1, 6)
    Assert.InRange(drawOne geometric, 1, 1000)
    Assert.InRange(drawOne hypergeometric, 0, 5)
    Assert.InRange(drawOne negativeBinomial, 0, 1000)
    Assert.InRange(drawOne poisson, 0, 1000)

[<Fact>]
let Moments_OfSimpleDistributions_MatchTheFormulas () =
    let die = DiscreteUniform(1, 6)

    Assert.Equal(3.5, die.Mean)
    Assert.Equal(35.0 / 12.0, die.Variance, 1e-12)
    Assert.Equal(sqrt (35.0 / 12.0), die.StandardDeviation, 1e-12)
    Assert.Equal(1.0 / 6.0, die.Probability 3, 1e-12)
    Assert.Equal(5.0, Binomial(10, 0.5).Mean, 1e-12)

[<Fact>]
let LogDensities_WithDual_GiveTheirDerivative () =
    // the derivative by x, beside the same one from two values close by
    let check (logDensity: Dual -> Dual) =
        let answer = logDensity (Dual(0.6, 1.0))
        let above, below = logDensity (Dual(0.6 + 1e-5, 0.0)), logDensity (Dual(0.6 - 1e-5, 0.0))
        Assert.Equal((above.Value - below.Value) / 2e-5, answer.Derivative, 1e-6)

    check (Beta(2.0, 3.0).LogDensity)
    check (Cauchy(0.0, 1.0).LogDensity)
    check (ChiSquared(3.0).LogDensity)
    check (Exponential(2.0).LogDensity)
    check (Gamma(2.0, 3.0).LogDensity)
    check (Laplace(0.0, 1.0).LogDensity)
    check (LogNormal(Normal.FromStandardDeviation(0.0, 1.0)).LogDensity)
    check (Normal.FromStandardDeviation(0.0, 1.0).LogDensity)
    check (StudentT(5.0).LogDensity)
    check (Uniform(0.0, 1.0).LogDensity)

[<Fact>]
let Fit_ToPositiveValues_KeepsTheirMean () =
    // the mean of each fit is the mean of the values
    let mean = Array.average values
    Assert.Equal(mean, Exponential.Fit(values).Mean, 1e-9)
    Assert.Equal(mean, Gamma.Fit(values).Mean, 1e-6)
    Assert.Equal(mean, InverseGaussian.Fit(values).Mean, 1e-9)
    Assert.Equal(mean, Normal.Fit(values).Mean, 1e-9)
    Assert.Equal(values |> Array.averageBy log, LogNormal.Fit(values).Log.Mean, 1e-9)

[<Fact>]
let Fit_ToCounts_TakesWholeNumbers () =
    let counts = [| 1; 2; 3; 2 |]

    Assert.Equal(2.0, Poisson.Fit(counts).Mean, 1e-12)
    Assert.Equal(0.5, Geometric.Fit(counts).SuccessProbability, 1e-12)

[<Fact>]
let Fit_ToValuesOfADistribution_ComesNearIt () =
    // 200 values that are spread evenly over the distribution, so the fit has to find it again
    let evenly (distribution: IContinuousDistribution) =
        Array.init 200 (fun i -> distribution.Quantile((float i + 0.5) / 200.0))

    Assert.Equal(2.0, Beta.Fit(evenly (Beta(2.0, 3.0))).A, 0.1)
    Assert.Equal(2.0, Laplace.Fit(evenly (Laplace(0.0, 2.0))).Scale, 0.1)
    Assert.Equal(3.0, Pareto.Fit(evenly (Pareto(3.0, 1.0)), min = 1.0).Shape, 0.1)
    Assert.Equal(2.0, Weibull.Fit(evenly (Weibull(2.0, 1.0))).Shape, 0.1)
    Assert.Equal(2.0, GeneralizedExtremeValue.FitGumbel(evenly (GeneralizedExtremeValue(0.0, 2.0, 0.0))).Scale, 0.1)
    Assert.Equal(1.0, GeneralizedExtremeValue.Fit(evenly (GeneralizedExtremeValue(0.0, 1.0, 0.1))).Scale, 0.1)
    Assert.Equal(1.0, GeneralizedPareto.Fit(evenly (GeneralizedPareto(0.0, 1.0, 0.1)), threshold = 0.0).Scale, 0.1)

[<Fact>]
let MultivariateNormal_AtItsMean_HasTheHighestDensity () =
    let mean = [| 1.0; 2.0 |]
    let normal = MultivariateNormal(mean, identity)

    Assert.Equal(-(log (2.0 * Math.PI)), normal.LogDensity mean, 1e-12)
    Assert.Equal(2, normal.Sample(Random 1).Length)
    Assert.Equal(2.0, normal.Mean[1])
    Assert.Equal(1.0, normal.Covariance[0, 0])

    // four corners of a square around (0, 0)
    let corners = [| [| 1.0; 1.0 |]; [| 1.0; -1.0 |]; [| -1.0; 1.0 |]; [| -1.0; -1.0 |] |]
    Assert.Equal(0.0, MultivariateNormal.Fit(Matrix<float>.From corners).Mean[0], 1e-12)

    let smaller = MultivariateNormal.FromSubtraction(mean, identity, variancesBefore = ReadOnlySpan [| 2.0; 2.0 |])
    Assert.Equal(1.0, smaller.Mean[0])

[<Fact>]
let SharesAndCounts_InSeveralCategories_AddUp () =
    let shares = Dirichlet(ReadOnlySpan [| 1.0; 1.0; 2.0 |])
    let counts = Multinomial(trials = 10, weights = ReadOnlySpan [| 1.0; 1.0 |])

    Assert.Equal(0.5, shares.Mean[2], 1e-12)
    Assert.Equal(0.25, shares.Marginal(0).Mean, 1e-12)
    Assert.Equal(1.0, shares.Sample(Random 1).ToArray() |> Array.sum, 1e-12)
    Assert.Equal(log 3.0, shares.LogDensity(ReadOnlySpan [| 0.25; 0.25; 0.5 |]), 1e-9) // 3! * 0.5
    Assert.Equal(10, counts.Sample(Random 1) |> Array.sum)
    Assert.Equal(5.0, counts.Mean[0], 1e-12)
    Assert.Equal(252.0 / 1024.0, counts.Probability(ReadOnlySpan [| 5; 5 |]), 1e-12)
    Assert.Equal(log (252.0 / 1024.0), counts.LogProbability(ReadOnlySpan [| 5; 5 |]), 1e-12)

[<Fact>]
let Wishart_WithIdentityScale_HasItsDegreesOnTheDiagonal () =
    let wishart = Wishart(degreesOfFreedom = 5.0, scale = identity)
    let inverse = InverseWishart(5.0, identity)

    Assert.Equal(5.0, wishart.Mean[0, 0], 1e-12)
    Assert.Equal(0.5, inverse.Mean[0, 0], 1e-12) // 1 / (5 - 2 - 1)
    Assert.True(Double.IsFinite(wishart.LogDensity identity))
    Assert.True(Double.IsFinite(inverse.LogDensity identity))
    Assert.Equal(2, wishart.Sample(Random 1).Rows)
    Assert.Equal(2, inverse.Sample(Random 1).Rows)
