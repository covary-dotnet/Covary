using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>Matrices with a known stretch along each axis, which mirrors then hide. See KnownStretches.</summary>
public class StretchRules
{
    // each of n steps rounds by about 1e-16
    private const double Share = 1e-14;

    // of the whole matrix. At 2^600 a square is too large for a double, and at 2^-600 it is 0
    private static Generator<int> Scale { get; } = Generate.Frequency(
        (1, Generate.Constant(0)), (1, Generate.Between(-20, 20)), (1, Generate.Elements(-600, 600)));

    /// <summary>Either any values without units, or values from 1 to 9 on axes with units up to 1e15 apart.</summary>
    /// <remarks>
    /// With both, SymmetricEigen can lose digits on a small axis. It keeps them if no value is below 0.
    /// </remarks>
    private static Generator<(KnownStretches, int[] Units)> WithUnits { get; } = Generate.OneOf(
            Generate.Tuple(KnownStretches.Draw(-9, 9, halvings: 38), Generate.Constant(0).Array(1, 1)),
            Generate.Tuple(KnownStretches.Draw(1, 9, halvings: 0), Generate.Between(-26, 26).Array(1, 5)))
        .Select(drawn => (drawn.Item1 with { Columns = drawn.Item1.Rows }, drawn.Item2));

    [Fact]
    public void SymmetricEigen_WhenTheStretchesAreKnown_FindsThemAndSolvesEveryRow() =>
        Property.ForAll(WithUnits, Scale, (drawn, power) =>
        {
            var (known, units) = drawn;
            Property.Cover(units.Max() - units.Min() >= 20, 20, "units far apart");
            Property.Cover(known.Largest > 0 && known.Smallest < 1e-6 * known.Largest, 15, "tiny beside large");
            var (scale, hidden, n) = (Math.ScaleB(1, power), known.Symmetric(), known.Rows);
            double Unit(int i) => Math.ScaleB(1, units[i % units.Length]);
            var a = Matrix<double>.Create(n, n, (i, j) => hidden[i, j] * Unit(i) * Unit(j));

            var eigen = SymmetricEigen<double>.Factorize(a * scale);

            AssertOrthonormal(eigen.Vectors);
            var room = Share * n * known.Largest;
            if (units.All(unit => unit == 0)) AssertClose(known.InOrder(n), eigen.Values, scale, room);
            for (var k = 0; k < n; k++)
            {
                // rounding moves entry (i, j) by a share of the units of its own two axes, however small they are
                var v = eigen.Vectors.Column(k);
                var size = Enumerable.Range(0, n).Sum(j => Unit(j) * Math.Abs(v[j]));
                var missed = a * v - v * (eigen.Values[k] / scale);
                for (var i = 0; i < n; i++) Assert.InRange(Math.Abs(missed[i]), 0, room * Unit(i) * size);
            }
        }).CheckOn(300);

    [Fact]
    public void Svd_WhenTheStretchesAreKnown_FindsThemAndTheRank() =>
        Property.ForAll(KnownStretches.Draw(0, 9, halvings: 38), Scale, (known, power) =>
        {
            Property.Cover(known.Smallest == 0 && known.Largest > 0, 10, "singular");
            Property.Cover(known.Smallest > 0 && known.Smallest < 1e-6 * known.Largest, 5, "almost singular");
            Property.Cover(known.Rows < known.Columns, 20, "wide");
            var (scale, a, n) = (Math.ScaleB(1, power), known.Any(), Math.Min(known.Rows, known.Columns));
            var expected = known.InOrder(n);
            var room = Share * n * known.Largest;

            var svd = Svd<double>.Factorize(a * scale);

            AssertClose(expected, svd.Values, scale, room);
            Assert.Equal(expected.Count(value => value > 0), svd.Rank);
            if (known.Smallest == 0) Assert.Equal(double.PositiveInfinity, svd.ConditionNumber);
            else
            {
                // rounding moves the smallest value by up to the room
                var condition = known.Largest / known.Smallest;
                Assert.Equal(condition, svd.ConditionNumber, 2 * condition * room / known.Smallest);
            }

            AssertOrthonormal(svd.LeftVectors);
            AssertOrthonormal(svd.RightVectors);
            for (var k = 0; k < n; k++)
            {
                var missed = a * svd.RightVectors.Column(k) - svd.LeftVectors.Column(k) * (svd.Values[k] / scale);
                Assert.InRange(missed.Norm, 0, room);
            }
        }).CheckOn(300);

    private static void AssertClose(double[] expected, Vector<double> actual, double scale, double room)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var k = 0; k < expected.Length; k++) Assert.Equal(expected[k], actual[k] / scale, room);
    }

    private static void AssertOrthonormal(Matrix<double> vectors)
    {
        var products = vectors.Transpose() * vectors;
        var room = Share * vectors.Rows;
        for (var i = 0; i < products.Rows; i++)
        {
            for (var j = 0; j < products.Columns; j++) Assert.Equal(i == j ? 1 : 0, products[i, j], room);
        }
    }
}
