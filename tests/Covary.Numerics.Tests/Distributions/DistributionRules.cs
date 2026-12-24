using Covary.Numerics.Distributions;
using Covary.Tests;
using QuickCheck;
using static Covary.Numerics.Tests.Distributions.QuantileAssertions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// Quantile and CumulativeProbability are worked out by different formulas, so each is a check on the other. If both
/// were wrong together it would not show, so every distribution also has tests with values from outside or by hand.
/// </summary>
public class DistributionRules
{
    [Fact]
    public void Quantile_ForAnySettings_UndoesBothProbabilities() =>
        Property.ForAll(Distribution, Probability, (drawn, probability) =>
        {
            var (distribution, location) = drawn;
            Property.Cover(probability is < 1e-6 or > 1 - 1e-6, 20, "far into a tail");
            Property.Collect("distribution", distribution.GetType().Name);

            // x is location + scale * z, and rounding in that sum is a share of the location, even if x is near 0
            var room = 4e-16 * (Math.Abs(distribution.Quantile(probability)) + Math.Abs(location));
            AssertUndoesBothProbabilities(distribution, probability, accuracy: 1e-11, room);
        }).CheckOn(400);

    private static Generator<double> Probability { get; } = Generate.Frequency(
        (2, Generate.Between(1, 999).Select(thousandths => thousandths / 1000.0)),
        (1, HardNumbers.Positive(-15, -1)),
        (1, HardNumbers.Positive(-15, -1).Select(above => 1 - above)));

    /// <summary>From -0.9 to 0.9, and often close to 0, where (exp(shape * u) - 1) / shape loses its digits.</summary>
    private static Generator<double> TailShape { get; } = Generate.Build(
        Generate.Between(-9, 9), Generate.Between(1, 12), (digit, places) => digit / Math.Pow(10, places));

    /// <summary>
    /// Every continuous distribution, in any unit. The first nine have a location, which can be far from 0 beside their
    /// width.
    /// </summary>
    internal static Generator<(IContinuousDistribution Distribution, double Location)> Distribution { get; } =
        Generate.Build(
            HardNumbers.Offset, HardNumbers.Unit, HardNumbers.Positive(-1, 3), HardNumbers.Positive(-1, 3), TailShape,
            Generate.Between(0, 17),
            (start, scale, a, b, tail, kind) =>
            {
                var location = start * scale;
                IContinuousDistribution distribution = kind switch
                {
                    0 => Normal.FromStandardDeviation(location, scale),
                    1 => new Uniform(location, location + a * scale),
                    2 => new Triangular(location, location + a * scale, location + (a + b) * scale),
                    3 => new Laplace(location, scale),
                    4 => new Logistic(location, scale),
                    5 => new Cauchy(location, scale),
                    6 => new StudentT(1 + a, location, scale),
                    7 => new GeneralizedExtremeValue(location, scale, tail),
                    8 => new GeneralizedPareto(location, scale, tail),
                    9 => new LogNormal(Normal.FromStandardDeviation(Math.Log(scale), a / 1000)),
                    10 => new Exponential(scale),
                    11 => new Gamma(a, scale),
                    12 => new Weibull(a, scale),
                    13 => new Pareto(a, scale),
                    14 => new InverseGaussian(scale, a * scale),
                    15 => new ChiSquared(a),
                    16 => new Beta(a, b),
                    _ => new FisherF(a, b)
                };

                // exp(m + e) is about exp(m) * (1 + e), so rounding in the log m moves x by a share of x * m
                return (distribution, kind switch { < 9 => location, 9 => scale * Math.Log(scale), _ => 0 });
            });
}
