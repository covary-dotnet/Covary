using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>Matrices that are not symmetric, built from eigenvalues that are known by a formula.</summary>
public class EigenRules
{
    // a tridiagonal block of 12 rows can lose three digits to units that Eigen does not see
    private const double ValueShare = 1e-11;

    // a row adds up to 160 terms, and each is rounded by about 2e-16
    private const double VectorShare = 1e-13;

    [Fact]
    public void Factorize_WhenBlocksAreJoinedOneWay_KeepsTheValuesOfEachAndSolvesEveryRow() =>
        Property.ForAll(JoinedBlocks.Draw, problem =>
        {
            var blocks = problem.Blocks;
            Property.Cover(blocks.Any(block => block.Largest is > 0 and < 1e-9), 20, "a tiny block");
            Property.Cover(blocks.Any(block => Math.Abs(block.Step) >= 10 && block.Rows > 1), 20, "units far apart");
            Property.Cover(blocks.Any(block => block.Rows > 1 && block.Link <= -20), 10, "values that nearly agree");
            var a = problem.A();

            var eigen = Eigen.Factorize(a);

            AssertHasTheValuesOf(blocks, eigen.Values);

            // with units, a row has larger terms than the room below allows for
            if (blocks.All(block => block.Step == 0)) AssertSolvesEveryRow(problem, a, eigen);
        }).CheckOn(150, turns: 2);

    [Fact]
    public void IsNearlyDefective_InAnyUnits_IsTrueOnlyIfAVectorAlmostDependsOnTheOthers() =>
        Property.ForAll(ChainOfValues.Draw, chain =>
        {
            // the limit is 1.5e-6, and units that are matched to a factor of 2 can move the sine a little
            var sine = chain.SmallestSine();
            var (isDefective, isNot) = (sine < 1.5e-7, sine > 1.5e-5);

            // rounding can hide a vector that is missing if only a small entry joins two equal values
            if (chain.Link < -5) isDefective = false;
            Property.Cover(isDefective, 20, "defective, or almost");
            Property.Cover(isNot && chain.Length > 1, 10, "different vectors, some of them close");

            var actual = Eigen.Factorize(chain.A()).IsNearlyDefective;

            if (isDefective) Assert.True(actual);
            if (isNot) Assert.False(actual);
        }).CheckOn(300);

    private static void AssertHasTheValuesOf(TridiagonalBlock[] blocks, Vector<Complex> values)
    {
        // the smallest blocks choose first, because a value near 0 of a large one can be close to all of theirs
        var left = values.ToArray().ToList();
        foreach (var block in blocks.OrderBy(block => block.Largest))
        {
            foreach (var expected in block.Values())
            {
                var closest = left.MinBy(value => (value - expected).Magnitude);
                left.Remove(closest);
                Assert.Equal(0, (closest - expected).Magnitude, ValueShare * block.Largest);
            }
        }
    }

    /// <summary>Checks that A * v = value * v, where each row may only miss a share of its own terms.</summary>
    private static void AssertSolvesEveryRow(JoinedBlocks problem, Matrix<double> a, Eigen eigen)
    {
        var (blocks, places) = (problem.Blocks, problem.Places);
        for (var k = 0; k < a.Rows; k++)
        {
            var (value, v) = (eigen.Values[k], eigen.Vectors.Column(k));

            // a value is only known to within the rounding of the largest block that has it
            var size = blocks.Where(block => block.Values().Any(own =>
                (own - value).Magnitude <= ValueShare * block.Largest)).Max(block => block.Largest);
            var longest = new double[blocks.Length];
            for (var i = 0; i < v.Length; i++)
            {
                longest[places[i].Block] = Math.Max(longest[places[i].Block], v[i].Magnitude);
            }

            for (var i = 0; i < v.Length; i++)
            {
                var missed = -value * v[i];
                for (var j = 0; j < v.Length; j++) missed += a[i, j] * v[j];

                // if both sizes are 0, nothing says how large rounding is, and Eigen takes that of the largest entry
                var b = places[i].Block;
                var own = blocks[b].Largest + size;
                var room = (own == 0 ? a.LargestMagnitude : own) * longest[b];
                for (var q = b + 1; q < blocks.Length; q++) room += problem.LargestJoin(b, q) * longest[q];

                Assert.InRange(missed.Magnitude, 0, VectorShare * room);
            }
        }
    }
}
