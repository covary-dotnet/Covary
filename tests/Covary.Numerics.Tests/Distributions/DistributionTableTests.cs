using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// The far ends of the distributions against the values of <see cref="DistributionTables"/>. If P and 1 - P are only
/// asked to add up to 1, a P of 1e-20 can be wrong in every digit. So each is compared on its own, by relative error.
/// </summary>
/// <remarks>As in DistributionTests, the distributions of whole numbers are dynamic.</remarks>
public class DistributionTableTests
{
    [Fact]
    public void Probabilities_WhenFarIntoBothTails_MatchTheTables()
    {
        Assert.All(DistributionTables.Continuous, table =>
        {
            var distribution = (IContinuousDistribution)table.Distribution;
            AssertPoints(
                table, distribution.LogDensity, distribution.Density,
                distribution.CumulativeProbability, distribution.ProbabilityAbove);
        });

        Assert.All(DistributionTables.WholeNumbers, table =>
        {
            dynamic distribution = table.Distribution;
            AssertPoints(
                table,
                x => distribution.LogProbability((int)x),
                x => distribution.Probability((int)x),
                x => distribution.CumulativeProbability((int)x),
                x => distribution.ProbabilityAbove((int)x));
        });
    }

    [Fact]
    public void Quantile_WhenFarIntoBothTails_MatchesTheTables()
    {
        Assert.All(DistributionTables.Continuous, table => Assert.All(table.Quantiles, row =>
            AssertClose(
                table, $"Quantile({row.Probability:R})", row.X,
                ((IContinuousDistribution)table.Distribution).Quantile(row.Probability), table.Accuracy)));

        Assert.All(DistributionTables.WholeNumbers, table => Assert.All(table.Quantiles, row =>
            Assert.Equal((int)row.X, ((dynamic)table.Distribution).Quantile(row.Probability))));
    }

    [Fact]
    public void LogDensity_WhenThereAreSeveralValues_MatchesMpmath()
    {
        // far out, with tiny and huge settings. The textbook formulas in mpmath, with 50 digits
        var normal = new MultivariateNormal([0, 0], Matrix<double>.From([[1, -0.5], [-0.5, 4]]));
        AssertClose(-800000000002.49875, normal.LogDensity([1e6, 1e6]));
        AssertClose(-2.4987549864010385, normal.LogDensity([1e-6, 0]));

        AssertClose(652.7298068119481, new Dirichlet([1e-14, 1e-3, 2]).LogDensity([1e-300, 0.25, 0.75]));
        AssertClose(24.307136176032115, new Dirichlet([1e10, 2e10, 1e10]).LogDensity([0.25, 0.5, 0.25]));
        AssertClose(-693114.01506929923, new Dirichlet([1e6, 3, 1e-3]).LogDensity([0.5, 0.25, 0.25]));

        AssertClose(-23718.998110550402, new Multinomial(1000, [1e-10, 1, 1]).LogProbability([1000, 0, 0]));
        AssertClose(
            -21.521422132890839,
            new Multinomial(2_000_000_000, [1, 2, 1]).LogProbability([500_000_000, 1_000_000_000, 500_000_000]));

        // just above the 1 degree of freedom that is too few for two rows, and a million
        var scale = Matrix<double>.From([[2, 0.5], [0.5, 1]]);
        var x = Matrix<double>.From([[3, 1], [1, 2]]);
        AssertClose(-19.950065223577453, new Wishart(1.000001, scale).LogDensity(x));
        AssertClose(-19.885602683612541, new InverseWishart(1.000001, scale).LogDensity(x));
        AssertClose(-189401.23942294455, new Wishart(1e6, scale).LogDensity(1e6 * x));
        AssertClose(-124854.75657256016, new InverseWishart(1e6, scale).LogDensity(x / 1e6));

        static void AssertClose(double expected, double actual) => Assert.Equal(1, actual / expected, 1e-11);
    }

    [Fact]
    public void Tables_HaveEveryDistributionOfOneValue()
    {
        // these are a few plain numbers, whose own tests work them out by hand
        Type[] byHand = [typeof(Bernoulli), typeof(Categorical), typeof(DiscreteUniform)];
        var inTables = DistributionTables.Continuous.Concat(DistributionTables.WholeNumbers)
            .Select(table => table.Distribution.GetType());

        var missing = typeof(Normal).Assembly.GetExportedTypes()
            .Where(type => type.IsClass && type.GetMethod("CumulativeProbability") is not null)
            .Except(inTables)
            .Except(byHand)
            .Select(type => type.Name);

        Assert.Empty(missing);
    }

    private static void AssertPoints(
        DistributionTable table,
        Func<double, double> logDensity,
        Func<double, double> density,
        Func<double, double> below,
        Func<double, double> above) =>
        Assert.All(table.Points, row =>
        {
            // close to 0 a log has decimal places and not digits, because that is what the density gets from it
            var size = Math.Max(1, Math.Abs(row.Log));
            AssertClose(table, $"Log at {row.X:R}", row.Log, logDensity(row.X), table.Accuracy, size);

            // the density is e^log, so rounding a log of 700 costs it 700 times as much
            if (row.Log > -700)
                AssertClose(
                    table, $"Density at {row.X:R}", Math.Exp(row.Log), density(row.X), table.Accuracy + 4e-16 * size);

            AssertClose(table, $"Probability below {row.X:R}", row.Below, below(row.X), table.Accuracy);
            AssertClose(table, $"Probability above {row.X:R}", row.Above, above(row.X), table.Accuracy);
        });

    /// <summary>The size is what the error is a share of, if it is not the expected value itself.</summary>
    private static void AssertClose(
        DistributionTable table, string what, double expected, double actual, double accuracy, double? size = null)
    {
        if (actual == expected) return;

        var error = Math.Abs(actual - expected) / (size ?? Math.Abs(expected));
        Assert.True(
            error <= accuracy,
            $"{table.Distribution}: {what} is {actual:R}, but should be {expected:R}. That is off by {error:0.0e0}");
    }
}
