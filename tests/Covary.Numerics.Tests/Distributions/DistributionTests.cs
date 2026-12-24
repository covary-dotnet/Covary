using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>What every distribution promises, for all of the HardDistributions.</summary>
/// <remarks>
/// The distributions of whole numbers share the names of their members, but no interface. So they are dynamic here,
/// which looks up a member by its name when the test runs.
/// </remarks>
public class DistributionTests
{
    // the remarks on the distributions promise about 12 digits, and 11 for the largest settings
    private const double Accuracy = 1e-11;

    // every twentieth, and far into both tails
    private static readonly double[] Probabilities =
        [1e-15, .. Enumerable.Range(1, 19).Select(i => i / 20.0), 1 - 1e-15];

    [Fact]
    public void CumulativeProbability_GoesFromZeroToOneAndNeverFalls() =>
        Assert.All(HardDistributions.All, (dynamic distribution) =>
        {
            dynamic[] values = Values(distribution);
            var (lowest, highest) = values[0] is int
                ? ((dynamic)int.MinValue, (dynamic)int.MaxValue)
                : (double.NegativeInfinity, double.PositiveInfinity);

            Assert.Equal(0, distribution.CumulativeProbability(lowest));
            Assert.Equal(1, distribution.CumulativeProbability(highest));
            Assert.Equal(1, distribution.ProbabilityAbove(lowest));
            Assert.Equal(0, distribution.ProbabilityAbove(highest));

            var last = 0.0;
            foreach (var x in values)
            {
                double cumulative = distribution.CumulativeProbability(x);
                Assert.True(cumulative >= last, $"It falls from {last} to {cumulative} at {x}");
                last = cumulative;
            }
        });

    [Fact]
    public void ProbabilityAbove_AndCumulativeProbability_AddUpToOne() =>
        Assert.All(HardDistributions.All, (dynamic distribution) =>
        {
            foreach (var x in Values(distribution))
            {
                Assert.Equal(1, distribution.CumulativeProbability(x) + distribution.ProbabilityAbove(x), Accuracy);
            }
        });

    [Fact]
    public void ProbabilityAbove_WhenFarIntoTheTail_IsNotRoundedToZero() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            // twice as far from the median as 1e-15, where 1 - CumulativeProbability(x) is 0 for most of them
            double x = 2 * distribution.Quantile(1 - 1e-15) - distribution.Quantile(0.5);

            if (distribution.Density(x) > 0) Assert.True(distribution.ProbabilityAbove(x) > 0, $"It is 0 at {x}");
        });

    [Fact]
    public void ProbabilityAbove_WhenTheDistributionIsNotFromTheLibrary_CanKeepASmallAnswerToo()
    {
        // at a small distance d from the end the density is pi^2 / 4 * d^2, and the area beyond is pi^2 / 12 * d^3
        var distance = Math.ScaleB(1, -20);

        var above = new RaisedCosine(0, 1).ProbabilityAbove(1 - distance);

        AssertClose(Math.PI * Math.PI / 12 * Math.Pow(distance, 3), above);
    }

    [Fact]
    public void Quantile_WhenContinuous_UndoesBothProbabilities() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            foreach (var probability in Probabilities)
            {
                // the exact answer is between the doubles on both sides of x. One below 1e-300 is given as 0
                var x = distribution.Quantile(probability);
                var before = Math.BitDecrement(x);
                var after = x == 0 ? 1e-300 : Math.BitIncrement(x);

                Assert.InRange(
                    probability,
                    distribution.CumulativeProbability(before) * (1 - Accuracy),
                    distribution.CumulativeProbability(after) * (1 + Accuracy));
                Assert.InRange(
                    1 - probability,
                    distribution.ProbabilityAbove(after) * (1 - Accuracy),
                    distribution.ProbabilityAbove(before) * (1 + Accuracy));
            }
        });

    [Fact]
    public void Quantile_WhenWholeNumbers_IsTheFirstValueWithEnoughBelowIt() =>
        Assert.All(HardDistributions.WholeNumbers, (dynamic distribution) =>
        {
            foreach (var probability in Probabilities)
            {
                int value = distribution.Quantile(probability);

                // on the smaller side, because the cumulative probabilities of many values round to the same 1 - 1e-15
                if (probability < 0.5)
                {
                    Assert.InRange(
                        probability,
                        Math.BitIncrement(distribution.CumulativeProbability(value - 1)),
                        distribution.CumulativeProbability(value) * (1 + Accuracy));
                }
                else
                {
                    Assert.InRange(
                        1 - probability,
                        distribution.ProbabilityAbove(value) * (1 - Accuracy),
                        Math.BitDecrement(distribution.ProbabilityAbove(value - 1)));
                }
            }
        });

    [Fact]
    public void Quantile_WhenGivenACumulativeProbability_IsThatValue() =>
        Assert.All(HardDistributions.WholeNumbers, (dynamic distribution) =>
        {
            foreach (int value in Values(distribution))
            {
                // the cumulative probability is rounded by about 1e-16. Where the next value adds far more than that,
                // only one value can be meant
                double step = distribution.Probability(value + 1);
                if (distribution.Probability(value) == 0 || step < 1e-12) continue;

                Assert.Equal(value, distribution.Quantile(distribution.CumulativeProbability(value)));
            }
        });

    [Fact]
    public void Density_IsTheSlopeOfTheCumulativeProbability() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            foreach (var probability in Probabilities[1..^1])
            {
                double from = distribution.Quantile(0.999 * probability);
                double to = distribution.Quantile(probability);

                // near an end the density can be infinite, or x can have too few digits left to measure a width
                if (double.IsInfinity(distribution.Density(from)) || to - from < 1e-9 * Math.Abs(to)) continue;

                var area = Integral.Between(distribution.Density, from, to);
                double difference = distribution.CumulativeProbability(to) - distribution.CumulativeProbability(from);
                Assert.Equal(difference, area, Accuracy);
            }
        });

    [Fact]
    public void Probability_IsTheStepInBothProbabilities() =>
        Assert.All(HardDistributions.WholeNumbers, (dynamic distribution) =>
        {
            foreach (var x in Values(distribution))
            {
                // the error allowed is a share of the larger number, so a small tail has to keep its digits
                double probability = distribution.Probability(x);
                double below = distribution.CumulativeProbability(x);
                double above = distribution.ProbabilityAbove(x - 1);

                Assert.Equal(probability, below - distribution.CumulativeProbability(x - 1), Accuracy * below);
                Assert.Equal(probability, above - distribution.ProbabilityAbove(x), Accuracy * above);
            }
        });

    [Fact]
    public void LogDensity_IsTheLogOfTheDensity() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            foreach (var x in Values(distribution))
            {
                AssertClose(distribution.Density(x), Math.Exp(distribution.LogDensity(x)));
            }
        });

    [Fact]
    public void LogDensity_OfADraw_IsFinite() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            foreach (double draw in distribution.Sample(new Random(1), 1_000))
            {
                // with a shape of 0.001, about half of the draws are too small for a double, and are given as 0
                if (draw == 0) continue;

                double logDensity = distribution.LogDensity(draw);
                Assert.True(double.IsFinite(logDensity), $"It is {logDensity} at {draw}");
            }
        });

    [Fact]
    public void LogProbability_IsTheLogOfTheProbability() =>
        Assert.All(HardDistributions.WholeNumbers, (dynamic distribution) =>
        {
            foreach (var x in Values(distribution))
            {
                AssertClose(distribution.Probability(x), Math.Exp(distribution.LogProbability(x)));
            }
        });

    [Fact]
    public void MeanAndVariance_WhenContinuous_AreIntegrals() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            double mean = distribution.Mean;
            double deviation = distribution.StandardDeviation;

            // without a mean, measure from the median, and without a deviation, in ranges of the middle half
            double middle = double.IsFinite(mean) ? mean : distribution.Quantile(0.5);
            double scale = double.IsFinite(deviation)
                ? deviation
                : distribution.Quantile(0.75) - distribution.Quantile(0.25);
            double Above(double z) => distribution.ProbabilityAbove(middle + z * scale);
            double Below(double z) => distribution.CumulativeProbability(middle - z * scale);

            // a tail that falls as 1 / x^power has a mean only for a power above 1, and a variance only above 2
            var power = TailPower(Above);
            if (!double.IsFinite(mean))
            {
                Assert.True(power < 1 + 1e-6, $"The mean should be finite: the tail falls as 1 / x^{power}");

                // with a heavy tail on both sides, the average can go either way
                Assert.Equal(TailPower(Below) < 1 + 1e-6 ? double.NaN : double.PositiveInfinity, mean);
                Assert.Equal(double.NaN, distribution.Variance);
                return;
            }

            // integrating by parts turns the density into tail probabilities, which are finite and at most 1
            // with z = (x - mean) / scale, the average of z is the area under Above(z) - Below(z) for z above 0
            // and that of z^2 is the area under 2 * z * (Above(z) + Below(z)). For a finite deviation they are 0 and 1
            // z = sinh(t) is 1e17 at t = 40. A tail with no variance needs 1e130, and Integral is right to about 1e-10
            double Area(Func<double, double> f) =>
                Integral.Between(t => f(Math.Sinh(t)) * Math.Cosh(t), 0, double.IsFinite(deviation) ? 40 : 300);

            Assert.Equal(Area(Above), Area(Below), 1e-9);
            if (double.IsFinite(deviation))
            {
                Assert.Equal(1, Area(z => 2 * z * (Above(z) + Below(z))), 1e-9);
            }
            else
            {
                Assert.True(power < 2 + 1e-6, $"The variance should be finite: the tail falls as 1 / x^{power}");
                Assert.Equal(double.PositiveInfinity, distribution.Variance);
            }
        });

    [Fact]
    public void MeanAndVariance_WhenTheTailIsHeavy_AreFiniteJustAboveTheirLimits()
    {
        // the density of each falls as 1 / x^(1 + power), and the average of x^k is finite only for a power above k
        // the power is the shape of a Pareto, the degrees of a StudentT, and half of the degrees below in a FisherF
        AssertLimit(1, power => new Pareto(power, min: 1).Mean);
        AssertLimit(1, power => new FisherF(3, 2 * power).Mean);
        AssertLimit(2, power => new Pareto(power, min: 1).Variance);
        AssertLimit(2, power => new FisherF(3, 2 * power).Variance);
        AssertLimit(2, power => new StudentT(power).Variance);

        static void AssertLimit(double limit, Func<double, double> average)
        {
            Assert.Equal(double.PositiveInfinity, average(Math.BitDecrement(limit)));
            Assert.Equal(double.PositiveInfinity, average(limit));
            Assert.InRange(average(Math.BitIncrement(limit)), 1e14, double.MaxValue);
        }
    }

    [Fact]
    public void MeanAndVariance_WhenWholeNumbers_AreSums() =>
        Assert.All(HardDistributions.WholeNumbers, (dynamic distribution) =>
        {
            double mean = distribution.Mean;
            double variance = distribution.Variance;

            // one more at the end, because a rare value can be most of the variance
            int first = distribution.Quantile(Probabilities[0]);
            int last = distribution.Quantile(Probabilities[^1]) + 1;
            var average = 0.0;
            var averageSquare = 0.0;
            for (var x = first; x <= last; x++)
            {
                double probability = distribution.Probability(x);
                average += probability * x;
                averageSquare += probability * (x - mean) * (x - mean);
            }

            Assert.Equal(mean, average, Accuracy * Math.Max(Math.Abs(mean), Math.Sqrt(variance)));
            AssertClose(variance, averageSquare);
        });

    /// <summary>The power in 1 / z^power, which a heavy tail follows far out. Infinite if it is 0 there.</summary>
    private static double TailPower(Func<double, double> tail) =>
        tail(1e11) == 0 ? double.PositiveInfinity : Math.Log10(tail(1e10) / tail(1e11));

    /// <summary>Values to try, in order, from one tail to the other.</summary>
    private static dynamic[] Values(dynamic distribution)
    {
        dynamic[] quantiles = [.. Probabilities.Select(probability => distribution.Quantile(probability))];
        if (quantiles[0] is int first)
        {
            // one more at each end, and about 50 at most
            int count = quantiles[^1] - first + 3;
            var step = 1 + count / 50;

            return [.. Enumerable.Range(0, 1 + count / step).Select(i => first - 1 + i * step)];
        }

        // 5 steps between each two quantiles. Rounding can swap two that are close together, so sort them
        var steps = quantiles.Zip(quantiles.Skip(1), (left, right) =>
            Enumerable.Range(0, 5).Select(i => double.Lerp(left, right, i / 5.0)));

        return [.. steps.SelectMany(values => values).Order()];
    }

    /// <summary>Allows an error in digit 11 of the expected value, which can be infinite.</summary>
    private static void AssertClose(double expected, double actual) =>
        Assert.Equal(expected, actual, double.IsFinite(expected) ? Accuracy * Math.Abs(expected) : 0);

    [Fact]
    public void Members_WhenXIsFarFromTheScale_AreNeverNaN() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            // its square and x / scale can overflow, or round to 0, on the way to the answer
            foreach (var x in new[] { -1e300, -1e200, 1e-300, 1e200, 1e300 })
            {
                Assert.InRange(distribution.CumulativeProbability(x), 0, 1);
                Assert.InRange(distribution.ProbabilityAbove(x), 0, 1);
                Assert.False(double.IsNaN(distribution.LogDensity(x)), $"The log density at {x} is NaN");
            }
        });

    [Fact]
    public void Members_WhenXIsNaN_AreNaN() =>
        Assert.All(HardDistributions.Continuous, distribution =>
        {
            Assert.Equal(double.NaN, distribution.Density(double.NaN));
            Assert.Equal(double.NaN, distribution.LogDensity(double.NaN));
            Assert.Equal(double.NaN, distribution.CumulativeProbability(double.NaN));
            Assert.Equal(double.NaN, distribution.ProbabilityAbove(double.NaN));
        });

    [Theory]
    [InlineData(0.5, 1e-100, -230.83087424232926, -230.95165647996453)]
    [InlineData(1, 1e-100, -690.7755278982137, -690.7755278982137)]
    [InlineData(7.5, 1e-100, -6685.031133919491, -6675.48186666219)]
    [InlineData(0.5, 7e-24, -319.30206285063065, -319.4228450882659)]
    [InlineData(1, 7e-24, -690.7755278982137, -690.7755278982137)]
    [InlineData(7.5, 7e-24, -5534.905682011573, -5525.356414754272)]
    public void LogDensity_WhenXOverTheScaleIsBelowEveryNormalDouble_IsStillRight(
        double shape, double x, double gamma, double weibull)
    {
        // 1e-400 rounds to 0, and 7e-324 to 5e-324, the smallest double. Worked out with 40 digits in Python
        AssertClose(gamma, new Gamma(shape, 1e-300).LogDensity(x));
        AssertClose(weibull, new Weibull(shape, 1e300).LogDensity(x));
    }
}
