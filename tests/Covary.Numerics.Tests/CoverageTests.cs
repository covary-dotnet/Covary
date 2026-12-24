using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Tests.Distributions;
using Covary.Numerics.Tests.LinearAlgebra;

namespace Covary.Numerics.Tests;

/// <summary>Fails when a new type has no shared tests, so that nobody has to remember them.</summary>
public class CoverageTests
{
    [Fact]
    public void Factorizations_AreAllInTheSharedTests()
    {
        // these hold numbers, and factorise nothing
        string[] numbers = ["Matrix", "SparseMatrix", "BandedMatrix", "Vector", "VectorOperations"];

        // they come closer in steps, so they have tests of their own
        string[] iterative = ["ConjugateGradient", "Gmres", "LinearSolution", "NonNegativeLeastSquares"];
        var tests = typeof(DoubleFactorizationTests).GetMethods().Select(method => method.Name).ToArray();

        var missing = PublicTypesBeside(typeof(Matrix<>))
            .Except(numbers)
            .Except(iterative)
            .Where(name => !tests.Any(test => test.StartsWith(name + "_When")));

        Assert.True(
            !missing.Any(), $"Add to FactorizationTests, or to the exceptions here: {string.Join(", ", missing)}");
    }

    [Fact]
    public void Distributions_AreAllInTheSharedTests()
    {
        // their values are vectors or matrices, so there is no value or less, and no quantile
        string[] exceptions = ["MultivariateNormal", "Multinomial", "Dirichlet", "Wishart", "InverseWishart"];
        var tested = HardDistributions.All.Select(distribution => distribution.GetType().Name).ToArray();

        var missing = PublicTypesBeside(typeof(Normal)).Except(exceptions).Except(tested);

        Assert.True(
            !missing.Any(), $"Add to HardDistributions, or to the exceptions here: {string.Join(", ", missing)}");
    }

    [Fact]
    public void ContinuousDistributions_AreAllDrawnByTheRules()
    {
        var drawn = DistributionRules.Distribution.Sample(500, seed: 1).Select(sample => sample.Distribution.GetType());
        var missing = typeof(Normal).Assembly.GetExportedTypes()
            .Where(type => type.IsClass && type.IsAssignableTo(typeof(IContinuousDistribution)))
            .Except(drawn);

        Assert.True(
            !missing.Any(), $"Add to DistributionRules: {string.Join(", ", missing.Select(type => type.Name))}");
    }

    [Fact]
    public void Distributions_HaveATestedFitOrAReasonForNone()
    {
        string[] notYet = ["BetaBinomial", "Cauchy", "Dirichlet", "Logistic", "NegativeBinomial"];

        // the most likely range ends at the smallest and the largest value, which is always too narrow
        string[] ranges = ["Uniform", "DiscreteUniform"];

        // it is a guess, for when there are no values
        string[] guesses = ["Triangular"];

        // a share of the counts is the answer
        string[] shares = ["Bernoulli", "Binomial", "Categorical", "Multinomial"];

        // its likelihood can have several peaks
        string[] severalPeaks = ["StudentT"];

        // their settings come from the sizes of samples, and not from values
        string[] sampleSizes = ["ChiSquared", "FisherF", "Hypergeometric", "Wishart", "InverseWishart"];

        // its values are vectors, so MultivariateNormalTests has the same test for it
        var tested = FitTests.Continuous.Concat(FitTests.WholeNumbers)
            .Select(distribution => distribution.GetType().Name).Distinct().Append("MultivariateNormal");
        var fitted = PublicTypesBeside(typeof(Normal), withMember: "Fit").ToArray();
        string[] reasons = [.. notYet, .. ranges, .. guesses, .. shares, .. severalPeaks, .. sampleSizes];

        var untested = fitted.Except(tested);
        var undecided = PublicTypesBeside(typeof(Normal))
            .Where(type => fitted.Contains(type) == reasons.Contains(type));

        Assert.True(!untested.Any(), $"Add to FitTests: {string.Join(", ", untested)}");
        Assert.True(
            !undecided.Any(), $"Needs either a Fit or a reason here, and not both: {string.Join(", ", undecided)}");
    }

    /// <summary>The names of the public classes in the same namespace, without the `1 of a generic type.</summary>
    private static IEnumerable<string> PublicTypesBeside(Type type, string? withMember = null) =>
        from other in type.Assembly.GetExportedTypes()
        where other.Namespace == type.Namespace && !other.IsNested && !other.IsInterface
        where withMember is null || other.GetMember(withMember).Length > 0
        select other.Name.Split('`')[0];
}
