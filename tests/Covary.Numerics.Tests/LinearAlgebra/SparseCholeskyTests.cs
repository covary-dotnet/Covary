using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.HotPlate;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class SparseCholeskyTests
{
    [Fact]
    public void Solve_WhenGivenWorkedExample_FindsTheUnknowns()
    {
        // 4 * 1 + 2 * 2 = 8, 2 * 1 + 5 * 2 + 4 * 3 = 24 and 4 * 2 + 5 * 3 = 23
        // L = [2, 0, 0; 1, 2, 0; 0, 2, 1], so det(A) = (2 * 2 * 1)^2 = 16
        var a = Symmetric(3, (0, 0, 4), (1, 0, 2), (1, 1, 5), (2, 1, 4), (2, 2, 5));

        var cholesky = SparseCholesky<double>.Factorize(a);

        AssertClose([1, 2, 3], cholesky.Solve([8, 24, 23]), 1e-14);
        Assert.Equal(Math.Log(16), cholesky.LogDeterminant, 1e-14);
    }

    [Fact]
    public void Solve_WhenAPlateIsHeatedEvenly_AgreesWithSciPy()
    {
        // from scipy.sparse.linalg.spsolve
        var x = SparseCholesky<double>.Factorize(Plate(30)).Solve(Vector<double>.Create(900, _ => 1));

        Assert.Equal(2.00389192972875, x[0], 1e-12);
        Assert.Equal(70.6153426909967, x[15 * 30 + 15], 1e-11);
    }

    [Fact]
    public void Factorize_WhenThePlateIsLarge_LeavesOnlyRounding()
    {
        const int side = 100;
        var plate = Plate(side);
        var random = new Random(1);
        var heat = Vector<double>.Create(side * side, _ => random.NextDouble() - 0.5);

        var cholesky = SparseCholesky<double>.Factorize(plate);

        Assert.InRange((heat - plate * cholesky.Solve(heat)).Norm / heat.Norm, 0, 1e-14);

        // the eigenvalues of the plate are 4 - 2 * cos(i * pi / (side + 1)) - 2 * cos(j * pi / (side + 1))
        var waves = Enumerable.Range(1, side).Select(i => 2 * Math.Cos(i * Math.PI / (side + 1))).ToArray();
        var expected = waves.Sum(first => waves.Sum(second => Math.Log(4 - first - second)));
        Assert.Equal(expected, cholesky.LogDeterminant, 1e-8); // about 11,750
    }

    [Fact]
    public void Factorize_WhenPatternsAreRandom_AgreesWithTheDenseFactorization()
    {
        // whole numbers, with about 1 to 4 neighbours for each unknown. 51 of them are not positive definite, counted
        // by elimination in whole numbers without rounding. The smallest eigenvalue of the others is 0.04
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 500; trial++)
        {
            var n = random.Next(1, 30);
            var entries = Enumerable.Range(0, n).Select(i => (i, i, (double)random.Next(3, 12))).ToList();
            for (var link = random.Next(2 * n); link > 0; link--)
            {
                var (i, j) = (random.Next(n), random.Next(n));
                if (i > j) entries.Add((i, j, random.Next(-3, 4)));
            }

            var a = Symmetric(n, [.. entries]);
            var b = Vector<double>.Create(n, _ => random.Next(-3, 4));

            if (SymmetricEigen<double>.Factorize(a.ToMatrix()).Values.AsSpan().ToArray().Min() < 1e-10)
            {
                Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));
                refused++;
                continue;
            }

            var expected = Cholesky<double>.Factorize(a.ToMatrix());
            var actual = SparseCholesky<double>.Factorize(a);
            AssertClose(expected.Solve(b).AsSpan(), actual.Solve(b), 1e-10);
            Assert.Equal(expected.LogDeterminant, actual.LogDeterminant, 1e-10);
        }

        Assert.Equal(51, refused);
    }

    [Fact]
    public void Solve_WhenTheUnknownsAreInAnotherOrder_GivesTheSameAnswer()
    {
        var plate = Plate(12);
        var places = Enumerable.Range(0, 144).ToArray();
        new Random(1).Shuffle(places);
        var shuffled = SparseMatrix<double>.Create(
            144, 144, plate.Entries.Select(entry => (places[entry.Row], places[entry.Column], entry.Value)));
        var b = Vector<double>.Create(144, i => i % 5);

        var x = SparseCholesky<double>.Factorize(plate).Solve(b);
        var y = SparseCholesky<double>.Factorize(shuffled).Solve(
            Vector<double>.Create(144, i => b[Array.IndexOf(places, i)]));

        AssertClose(x, Vector<double>.Create(144, i => y[places[i]]), 1e-12);
    }

    [Fact]
    public void Factorize_WhenOneUnknownTouchesAllOthers_StillFitsInMemory()
    {
        // x_i - x_0 = 0 for every other i, and n * x_0 - (all others) = 1. So x_0 = 1, and all others are 1 too
        // taking x_0 first links all others to each other: 1.25 billion entries. Taking it last adds none, and leaves
        // n - (n - 1) = 1 as its pivot. The other pivots are 1, so det(A) = 1
        const int n = 50_000;
        var a = Symmetric(n, [(0, 0, n), .. Enumerable.Range(1, n - 1).SelectMany<int, (int, int, double)>(
            i => [(i, i, 1), (i, 0, -1)])]);

        var cholesky = SparseCholesky<double>.Factorize(a);

        AssertClose(
            Vector<double>.Create(n, _ => 1), cholesky.Solve(Vector<double>.Create(n, i => i == 0 ? 1 : 0)), 1e-9);
        Assert.Equal(0, cholesky.LogDeterminant, 1e-9);
    }

    [Fact]
    public void Factorize_WhenGivenAPlate_KeepsTheFactorSparse()
    {
        // the order takes the unknowns with the fewest neighbours first, and then this asks for 40 MB in all. It is
        // several times as much if the neighbours are miscounted. The bytes do not depend on how busy the machine is
        var plate = Plate(100);
        var before = GC.GetAllocatedBytesForCurrentThread();

        SparseCholesky<double>.Factorize(plate);

        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 100_000_000);
    }

    [Theory]
    [InlineData(1, 2, 1)] // [1, -1] . (A * [1, -1]) = 1 - 4 + 1
    [InlineData(-1, 0, 1)]
    [InlineData(0, 0, 1)] // a row of zeros
    [InlineData(0, 1, 0)]
    [InlineData(1, 1, 1)]
    [InlineData(0.07, 0.35, 1.75)] // the second row is 5 times the first, but rounding leaves a pivot of 4e-16
    public void Factorize_WhenMatrixIsNotPositiveDefinite_Refuses(double first, double both, double last)
    {
        var a = Symmetric(2, (0, 0, first), (1, 0, both), (1, 1, last));

        var error = Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));

        Assert.StartsWith("Matrix is not positive definite", error.Message);
    }

    [Fact]
    public void Factorize_WhenARowHasNoEntries_NamesIt()
    {
        var a = Symmetric(3, (0, 0, 1), (2, 2, 1));

        var error = Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));

        Assert.Contains("(row 1)", error.Message);
    }

    [Fact]
    public void Factorize_WhenRowsOnlyCompareNeighbours_Refuses()
    {
        // every row adds up to 0, so adding 5 to every unknown changes nothing. Rounding leaves a last pivot near 1e-14
        var plate = Plate(60);
        var sums = plate * Vector<double>.Create(3600, _ => 1);
        var a = SparseMatrix<double>.Create(
            3600, 3600, plate.Entries.Concat(Enumerable.Range(0, 3600).Select(i => (i, i, -sums[i]))));

        var error = Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));

        Assert.Contains("fix one unknown", error.Message);
    }

    [Fact]
    public void Factorize_WhenErrorsAddUpToMoreThanAPivot_Refuses()
    {
        // a chain of 1,000 unknowns, where only 1e-13 * x_0 says how large they are. No pivot is only rounding, but the
        // rounding of 1,000 equations adds up to more than 1e-13
        var a = Symmetric(1000, [(0, 0, 1e-13), .. Enumerable.Range(1, 999).SelectMany<int, (int, int, double)>(
            i => [(i, i, 1), (i - 1, i - 1, 1), (i, i - 1, -1)])]);

        Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));
    }

    [Fact]
    public void Factorize_WhenADifferenceIsMeasuredInAnotherUnit_Refuses()
    {
        // y = x + e * w, and z = 1000 * (y - x), so x and y determine it. x and w have a variance of 1 and a
        // covariance of 0.5. Rounding leaves a last pivot above 0, and would give a log determinant of -49
        const double e = 1e-5;
        var a = Symmetric(
            3,
            (0, 0, 1e6 * e * e), // z
            (1, 0, 1000 * e * (0.5 + e)), (1, 1, 1 + 2 * 0.5 * e + e * e), // y
            (2, 0, 1000 * 0.5 * e), (2, 1, 1 + 0.5 * e), (2, 2, 1)); // x

        Assert.Throws<CalculationException>(() => SparseCholesky<double>.Factorize(a));
    }

    [Fact]
    public void Solve_WhenRoundingDecidesTheAnswer_Refuses()
    {
        // almost singular, and just far enough from it to factorise. The rounding of b counts here as well
        var cholesky = SparseCholesky<double>.Factorize(Symmetric(2, (0, 0, 1), (1, 0, 1 - 6e-15), (1, 1, 1)));

        Assert.Throws<CalculationException>(() => cholesky.Solve([2, 2]));
    }

    [Fact]
    public void Factorize_WhenRoundingMakesTheHalvesDiffer_StillSolves()
    {
        var a = SparseMatrix<double>.Create(2, 2, [(0, 0, 2), (0, 1, 0.1 + 0.2), (1, 0, 0.3), (1, 1, 2)]);

        AssertClose([1, 1], SparseCholesky<double>.Factorize(a).Solve([2.3, 2.3]), 1e-15);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentNullException>("a", () => SparseCholesky<double>.Factorize(null!));

        var half = SparseMatrix<double>.Create(2, 2, [(0, 0, 2), (1, 0, 1), (1, 1, 2)]);
        Assert.Contains("entry (1, 0) is 1, but (0, 1) is 0. Store both halves", MessageFor(half));

        Assert.Contains("2 by 3", MessageFor(SparseMatrix<double>.Create(2, 3, [])));
        Assert.Contains("Entry (1, 1) is NaN", MessageFor(Symmetric(2, (0, 0, 1), (1, 1, double.NaN))));

        static string MessageFor(SparseMatrix<double> a) =>
            Assert.Throws<ArgumentException>("a", () => SparseCholesky<double>.Factorize(a)).Message;
    }

    [Fact]
    public void Solve_WhenBIsNotUsable_NamesTheProblem()
    {
        var cholesky = SparseCholesky<double>.Factorize(Plate(2));

        Assert.Throws<ArgumentException>("b", () => cholesky.Solve([1, 2]));
        var error = Assert.Throws<ArgumentException>("b", () => cholesky.Solve([1, double.NaN, 3, 4]));
        Assert.Contains("b[1]", error.Message);
    }

    [Fact]
    public void Solve_WhenThereAreNoEquations_GivesAnEmptyAnswer()
    {
        var cholesky = SparseCholesky<double>.Factorize(SparseMatrix<double>.Create(0, 0, []));

        Assert.Equal((0, 0), (cholesky.Solve([]).Length, cholesky.LogDeterminant));
    }

    /// <summary>Fills in the upper half from the entries of the lower one.</summary>
    private static SparseMatrix<double> Symmetric(int size, params (int Row, int Column, double Value)[] lower) =>
        SparseMatrix<double>.Create(size, size, lower.Concat(
            lower.Where(entry => entry.Row != entry.Column).Select(entry => (entry.Column, entry.Row, entry.Value))));
}
