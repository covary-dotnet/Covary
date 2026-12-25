using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class SparseLuTests
{
    [Fact]
    public void Solve_WhenGivenWorkedExample_FindsTheUnknowns()
    {
        // [ 2 . 1 ]     2 * 1 + 3 = 5
        // [ 1 4 . ]     1 + 4 * 2 = 9
        // [ . 2 3 ]     2 * 2 + 3 * 3 = 13
        var a = SparseMatrix<double>.Create(3, 3, [(0, 0, 2), (0, 2, 1), (1, 0, 1), (1, 1, 4), (2, 1, 2), (2, 2, 3)]);

        AssertClose([1, 2, 3], SparseLu<double>.Factorize(a).Solve([5, 9, 13]), 1e-15);
    }

    [Fact]
    public void Solve_WhenTheDiagonalIsZero_SwapsRows()
    {
        // y = 2, 3z = 9 and x + y = 3
        var a = SparseMatrix<double>.Create(3, 3, [(0, 1, 1), (1, 2, 3), (2, 0, 1), (2, 1, 1)]);

        AssertClose([1, 2, 3], SparseLu<double>.Factorize(a).Solve([2, 9, 3]), 1e-15);
    }

    [Fact]
    public void Solve_WhenPeopleQueue_FindsTheShareOfEachLength()
    {
        // somebody arrives at a rate of 1, and is served at a rate of 2. In the long run as many go from i people to
        // i + 1 as come back: p_i = 2 * p_{i + 1}, so each length is half as likely as the one before
        const int longest = 40;
        var entries = new List<(int, int, double)> { (0, 0, 1) }; // p_0 is held at 1
        for (var i = 1; i <= longest; i++)
        {
            // what leaves i people equals what comes from i - 1 and i + 1
            entries.AddRange([(i, i, i < longest ? 3 : 2), (i, i - 1, -1)]);
            if (i < longest) entries.Add((i, i + 1, -2));
        }

        var a = SparseMatrix<double>.Create(longest + 1, longest + 1, entries);
        var p = SparseLu<double>.Factorize(a).Solve(Vector<double>.Create(longest + 1, i => i == 0 ? 1 : 0));

        AssertClose(Vector<double>.Create(longest + 1, i => Math.Pow(0.5, i)), p, 1e-15);
    }

    [Fact]
    public void Solve_WhenHeatMovesWithACurrent_AgreesWithSciPy()
    {
        // from scipy.sparse.linalg.spsolve
        var x = SparseLu<double>.Factorize(Current(side: 30, strength: 0.8)).Solve(Vector<double>.Create(900, _ => 1));

        Assert.Equal(0.428302775349853, x[0], 1e-12);
        Assert.Equal(9.99356556472444, x[15 * 30 + 15], 1e-11);
    }

    [Theory]
    [InlineData(1, 149)]
    [InlineData(0.1, 148)] // tenths are rounded, so where a pivot should be 0 there is often about 1e-17
    public void Solve_WhenPatternsAreRandom_AgreesWithLu(double unit, int singular)
    {
        // small whole numbers make 149 of them singular, counted by elimination in whole numbers without rounding, and
        // both must refuse those and no other. Some have empty rows, zeros on the diagonal, or separate blocks
        // in tenths one has an answer: its first unknown touches no other, and 0.1 + 0.2 - 0.1 - 0.2 is -3e-17 there
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 1000; trial++)
        {
            var n = random.Next(1, 20);
            var entries = Enumerable.Range(0, random.Next(2 * n, 4 * n))
                .Select(_ => (random.Next(n), random.Next(n), unit * random.Next(-2, 3))).ToList();
            var places = Enumerable.Range(0, n).ToArray();
            random.Shuffle(places);
            entries.AddRange(places.Select((place, i) => (i, place, unit * random.Next(1, 4))));
            var a = SparseMatrix<double>.Create(n, n, entries);
            var b = Vector<double>.Create(n, _ => random.Next(-3, 4));

            var expected = SolveOrRefuse(() => Lu<double>.Factorize(a.ToMatrix()).Solve(b));
            var x = SolveOrRefuse(() => SparseLu<double>.Factorize(a).Solve(b));

            Assert.Equal(expected is null, x is null);
            if (x is null) refused++;
            else AssertClose(expected!, x, 1e-12 * (1 + expected!.Norm) / unit);
        }

        Assert.Equal(singular, refused);
    }

    [Fact]
    public void Solve_WhenRowsHaveVeryDifferentUnits_StillFindsTheUnknowns()
    {
        var plain = Current(side: 20, strength: 0.8);
        double Unit(int row) => Math.Pow(10, row % 9 - 4);
        var a = SparseMatrix<double>.Create(
            400, 400, plain.Entries.Select(e => (e.Row, e.Column, e.Value * Unit(e.Row))));
        var x = Vector<double>.Create(400, i => 1 + i % 7);

        AssertClose(x, SparseLu<double>.Factorize(a).Solve(a * x), 1e-12);
    }

    [Fact]
    public void Factorize_WhenOneUnknownTouchesAllOthers_StillFitsInMemory()
    {
        // 2 * x_i - x_0 = 1 for every other i, and n * x_0 + (all others) = 2n - 1, so every x is 1
        // taking x_0 first links all others to each other: 2.5 billion entries
        const int n = 50_000;
        var a = SparseMatrix<double>.Create(n, n, Enumerable.Range(1, n - 1).SelectMany<int, (int, int, double)>(
            i => [(i, i, 2), (i, 0, -1), (0, i, 1)]).Append((0, 0, n)));

        var x = SparseLu<double>.Factorize(a).Solve(Vector<double>.Create(n, i => i == 0 ? 2 * n - 1 : 1));

        AssertClose(Vector<double>.Create(n, _ => 1), x, 1e-12);
    }

    [Fact]
    public void Factorize_WhenTheCurrentIsStrong_KeepsTheFactorsSparse()
    {
        // the largest entry of a column is often off the diagonal here. Always taking that one leaves the order that
        // was chosen, and asks for many times as many bytes
        var a = Current(side: 80, strength: 6);
        var before = GC.GetAllocatedBytesForCurrentThread();

        SparseLu<double>.Factorize(a);

        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 60_000_000);
    }

    [Fact]
    public void Factorize_WhenMatrixIsSingular_Refuses()
    {
        // an empty row, an empty column, a row that is 3 times another, where rounding leaves a pivot of 2e-16, and
        // rows that only compare neighbours
        AssertRefuses((0, 0, 1), (0, 1, 1), (2, 2, 1));
        AssertRefuses((0, 0, 1), (1, 0, 1), (2, 2, 1));
        AssertRefuses((0, 0, 0.1), (0, 1, 0.3), (1, 0, 0.3), (1, 1, 0.9), (2, 2, 1));
        AssertRefuses((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 3), (1, 2, -2), (2, 1, -1), (2, 2, 1));

        static void AssertRefuses(params (int, int, double)[] entries)
        {
            var a = SparseMatrix<double>.Create(3, 3, entries);
            var error = Assert.Throws<CalculationException>(() => SparseLu<double>.Factorize(a));
            Assert.StartsWith("Matrix is singular, to within rounding", error.Message);
        }
    }

    [Fact]
    public void Solve_WhenRoundingDecidesTheAnswer_Refuses()
    {
        // each unknown is the one before, and only 1e-13 * x_0 says how large they are. The pivots are fine, but the
        // rounding of 1,000 equations adds up to more than 1e-13
        var entries = new List<(int, int, double)> { (0, 0, 1 + 1e-13), (0, 999, -1) };
        for (var i = 1; i < 1000; i++) entries.AddRange([(i, i, 1), (i, i - 1, -1)]);
        var lu = SparseLu<double>.Factorize(SparseMatrix<double>.Create(1000, 1000, entries));

        Assert.Throws<CalculationException>(() => lu.Solve(Vector<double>.Create(1000, i => Math.Sin(i))));
    }

    [Fact]
    public void FactorizeAndSolve_WhenArgumentsAreNotUsable_NameTheProblem()
    {
        Assert.Throws<ArgumentNullException>("a", () => SparseLu<double>.Factorize(null!));
        Assert.Contains("2 by 3", MessageFor(SparseMatrix<double>.Create(2, 3, [])));
        Assert.Contains("Entry (1, 0) is NaN", MessageFor(SparseMatrix<double>.Create(2, 2, [(1, 0, double.NaN)])));

        var lu = SparseLu<double>.Factorize(Current(side: 2, strength: 1));
        Assert.Throws<ArgumentException>("b", () => lu.Solve([1, 2]));
        Assert.Contains("b[1]", Assert.Throws<ArgumentException>("b", () => lu.Solve([1, double.NaN, 3, 4])).Message);

        static string MessageFor(SparseMatrix<double> a) =>
            Assert.Throws<ArgumentException>("a", () => SparseLu<double>.Factorize(a)).Message;
    }

    [Fact]
    public void Solve_WhenThereAreNoEquations_GivesAnEmptyAnswer() =>
        Assert.Equal(0, SparseLu<double>.Factorize(SparseMatrix<double>.Create(0, 0, [])).Solve([]).Length);

    /// <summary>
    /// A plate of side * side points in a current from the left, which brings the heat of the point on that side.
    /// </summary>
    private static SparseMatrix<double> Current(int side, double strength)
    {
        var plate = HotPlate.Plate(side).Entries.Select(e =>
            (e.Row, e.Column, e.Value + (e.Column == e.Row - 1 ? -strength : e.Column == e.Row + 1 ? strength : 0)));

        return SparseMatrix<double>.Create(side * side, side * side, plate);
    }

    private static Vector<double>? SolveOrRefuse(Func<Vector<double>> solve)
    {
        try
        {
            return solve();
        }
        catch (CalculationException)
        {
            return null;
        }
    }
}
