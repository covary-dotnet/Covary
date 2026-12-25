using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class BandedLuTests
{
    [Fact]
    public void Solve_WhenEachUnknownTouchesItsNeighbours_FindsThem()
    {
        // 2x + y = 4, x + 2y + z = 8 and y + 2z = 8, so x = 1, y = 2 and z = 3
        var a = BandedMatrix<double>.Create(3, below: 1, above: 1, (i, j) => i == j ? 2 : 1);

        var lu = BandedLu<double>.Factorize(a);
        double[] totals = [4, 8, 8];
        AssertClose([1, 2, 3], lu.Solve(totals), 1e-15);
        AssertClose([1, 2, 3], lu.Solve(Vector<double>.From(totals)), 1e-15);
    }

    [Fact]
    public void Factorize_WhenEveryStepSwapsRows_MakesRoomForThem()
    {
        // [ 1 1 0 0 ]     1 + 2 = 3
        // [ 4 1 1 0 ]     4 + 2 + 3 = 9
        // [ 0 4 1 1 ]     8 + 3 + 4 = 15
        // [ 0 0 4 1 ]     12 + 4 = 16
        var a = BandedMatrix<double>.Create(4, below: 1, above: 1, (i, j) => i == j + 1 ? 4 : 1);

        AssertClose([1, 2, 3, 4], BandedLu<double>.Factorize(a).Solve([3, 9, 15, 16]), 1e-14);
    }

    [Fact]
    public void Solve_WhenALongRodIsHeatedEvenly_FindsTheParabola()
    {
        // 2 * x_i - x_{i-1} - x_{i+1} = 1, with 0 beyond both ends. The answer is x_i = i * (n + 1 - i) / 2, counted
        // from 1: its second difference is -1
        const int n = 1000;
        var a = BandedMatrix<double>.Create(n, 1, 1, (i, j) => i == j ? 2 : -1);

        var x = BandedLu<double>.Factorize(a).Solve(Vector<double>.Create(n, _ => 1));

        // the largest is 125,250
        AssertClose(Vector<double>.Create(n, i => (i + 1) * (n - i) / 2.0), x, 1e-8);
    }

    [Fact]
    public void Solve_WhenARodCoolsInManySteps_ShrinksAWaveByTheSameShareEachTime()
    {
        // (1 + 2k) * new_i - k * new_{i-1} - k * new_{i+1} = old_i. For half a wave, sin(pi * i / (n + 1)), the second
        // difference is -4 * sin(pi / (2 * (n + 1)))^2 times itself, so each step divides it by 1 + 4k * that square
        const int n = 200;
        const double k = 50;
        var step = BandedLu<double>.Factorize(BandedMatrix<double>.Create(n, 1, 1, (i, j) => i == j ? 1 + 2 * k : -k));
        var start = Vector<double>.Create(n, i => Math.Sin(Math.PI * (i + 1) / (n + 1)));

        var rod = start;
        for (var time = 0; time < 100; time++) rod = step.Solve(rod);

        var share = 1 / (1 + 4 * k * Math.Pow(Math.Sin(Math.PI / (2 * (n + 1))), 2));
        AssertClose(start * Math.Pow(share, 100), rod, 1e-12);
    }

    [Fact]
    public void Solve_WhenBandsAreRandom_AgreesWithLu()
    {
        // small whole numbers make 875 of them singular, counted by elimination in whole numbers without rounding, and
        // both must refuse those and no other
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 2000; trial++)
        {
            var n = random.Next(1, 14);
            var a = BandedMatrix<double>.Create(n, random.Next(4), random.Next(4), (_, _) => random.Next(-2, 3));
            var b = Vector<double>.Create(n, _ => random.Next(-3, 4));

            var expected = SolveOrRefuse(() => Lu<double>.Factorize(a.ToMatrix()).Solve(b));
            var x = SolveOrRefuse(() => BandedLu<double>.Factorize(a).Solve(b));

            Assert.Equal(expected is null, x is null);
            if (x is null) refused++;
            else AssertClose(expected!, x, 1e-11 * (1 + expected!.Norm));
        }

        Assert.Equal(875, refused);
    }

    [Fact]
    public void Factorize_WhenOnlyRoundingHidesThatItIsSingular_RefusesWhatLuDoes()
    {
        // tenths are rounded, so where a pivot should be 0 there is often about 1e-17
        var random = new Random(1);
        for (var trial = 0; trial < 2000; trial++)
        {
            var a = BandedMatrix<double>.Create(6, 2, 2, (_, _) => random.Next(-2, 3) * 0.1);

            var error = Record.Exception(() => BandedLu<double>.Factorize(a));

            Assert.Equal(Lu<double>.Factorize(a.ToMatrix()).IsSingular, error is CalculationException);
        }
    }

    [Fact]
    public void Factorize_WhenRowsOnlyCompareNeighbours_Refuses()
    {
        // the rows add up to 0: add 5 to every unknown, and nothing changes
        var a = BandedMatrix<double>.Create(100, 1, 1, (i, j) => i != j ? -1 : i is 0 or 99 ? 1 : 2);
        var error = Assert.Throws<CalculationException>(() => BandedLu<double>.Factorize(a));
        Assert.Contains("fix one unknown", error.Message);

        // the first one is now known
        a[0, 1] = 0;
        AssertClose(
            Vector<double>.Create(100, _ => 5),
            BandedLu<double>.Factorize(a).Solve(Vector<double>.Create(100, i => i == 0 ? 5 : 0)), 1e-12);
    }

    [Fact]
    public void Factorize_WhenAPivotIsOnlyRounding_Refuses()
    {
        // row 0 is 3 * row 1, but 0.3 - (0.1 / 0.3) * 0.9 leaves about -6e-17 for the last pivot
        var a = BandedMatrix<double>.Create(2, 1, 1, (i, j) => i == 0 ? 0.3 + 0.6 * j : 0.1 + 0.2 * j);

        // row 2 is row 0 + row 1, and rounding from two steps adds up. This is from LuTests
        double[] entries = [0.1, 0.1, 0.2, 0.6, 0.7, 0.1, 0.7, 0.8, 0.3];
        var twoSteps = BandedMatrix<double>.Create(3, 2, 2, (i, j) => entries[3 * i + j]);

        Assert.Throws<CalculationException>(() => BandedLu<double>.Factorize(a));
        Assert.Throws<CalculationException>(() => BandedLu<double>.Factorize(twoSteps));
        Assert.Throws<CalculationException>(() => BandedLu<double>.Factorize(new BandedMatrix<double>(3, 1, 1)));
    }

    [Fact]
    public void Solve_WhenRoundingErrorsGrow_LooksAtTheAnswerAndNotOnlyAtTheMatrix()
    {
        // the example of LuTests: x_t = 1.1 * x_{t-1} + b_t makes an error 1.1^399 = 3e16 times larger
        var lu = BandedLu<double>.Factorize(BandedMatrix<double>.Create(400, 1, 0, (i, j) => i == j ? 1 : -1.1));

        var growing = lu.Solve(Vector<double>.Create(400, t => t == 0 ? 1 : 0));
        Assert.Equal(1, growing[399] / Math.Pow(1.1, 399), 1e-12);

        var error = Assert.Throws<CalculationException>(
            () => lu.Solve(Vector<double>.Create(400, t => t == 0 ? 1 : -0.1)));
        Assert.Contains("Rounding can change this answer", error.Message);
    }

    [Fact]
    public void Solve_WhenUnknownsHaveTheirOwnUnits_StillAnswers()
    {
        // 1e-20 * y = 1 has a clear answer, and so has 3x + y = 7 with x = 0
        var units = BandedMatrix<double>.Create(2, 0, 0, (i, _) => i == 0 ? 1 : 1e-20);
        AssertClose([1, 1], BandedLu<double>.Factorize(units).Solve([1, 1]).PointwiseMultiply([1, 1e-20]), 1e-15);

        var zero = BandedMatrix<double>.Create(2, 1, 0, (i, j) => i > j ? 3 : 1);
        var x = BandedLu<double>.Factorize(zero).Solve([0, 7]);
        Assert.Equal(0, x[0], 1e-30);
        Assert.Equal(7, x[1], 1e-15);
    }

    [Fact]
    public void Solve_WhenGivenFloats_UsesTheRoundingErrorOfAFloat()
    {
        // (k + 1) * x + k * y = 1 and k * x + (k - 1) * y = 2 have the answer x = k + 1 and y = -(k + 2)
        // k^2 = 1e6 uses all the digits of a float
        var a = BandedMatrix<double>.Create(2, 1, 1, (i, j) => 1001 - i - j);
        var floats = BandedMatrix<float>.Create(2, 1, 1, (i, j) => 1001 - i - j);

        AssertClose([1001, -1002], BandedLu<double>.Factorize(a).Solve([1, 2]), 1e-6);
        Assert.Throws<CalculationException>(() => BandedLu<float>.Factorize(floats).Solve([1, 2]));
    }

    [Fact]
    public void Solve_WhenTheMatrixChangesAfterwards_StillAnswersForTheOldOne()
    {
        var a = BandedMatrix<double>.Create(3, 1, 1, (i, j) => i == j ? 2 : 1);
        var lu = BandedLu<double>.Factorize(a);
        Assert.Equal((2, 1), (a[0, 0], a[1, 0]));

        a[0, 0] = 100;

        AssertClose([1, 2, 3], lu.Solve([4, 8, 8]), 1e-15);
    }

    [Fact]
    public void FactorizeAndSolve_WhenArgumentsAreNotUsable_NameTheProblem()
    {
        var a = BandedMatrix<double>.Create(3, 1, 1, (i, j) => i == j ? 2 : 1);
        var lu = BandedLu<double>.Factorize(a);

        Assert.Throws<ArgumentException>("b", () => lu.Solve([1, 2]));
        var value = Assert.Throws<ArgumentException>("b", () => lu.Solve([1, double.NaN, 3]));
        Assert.Contains("b[1]", value.Message);

        a[2, 1] = double.PositiveInfinity;
        var entry = Assert.Throws<ArgumentException>("a", () => BandedLu<double>.Factorize(a));
        Assert.Contains("(2, 1)", entry.Message);
    }

    [Fact]
    public void Solve_WhenThereAreNoEquations_GivesAnEmptyAnswer()
    {
        Assert.Equal(0, BandedLu<double>.Factorize(new BandedMatrix<double>(0, 1, 1)).Solve([]).Length);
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
