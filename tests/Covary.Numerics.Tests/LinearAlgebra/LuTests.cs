using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class LuTests
{
    [Fact]
    public void Factorize_WhenGivenTwoEquations_SolvesThemAndFindsTheDeterminant()
    {
        // 2x +  y = 5
        //  x + 3y = 10    take half of the first: 2.5y = 7.5, so y = 3 and x = (5 - 3) / 2 = 1
        // the determinant is 2 * 2.5 = 5
        var lu = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));

        AssertClose([1, 3], lu.Solve(Vector<double>.From([5, 10])), 1e-14);
        Assert.Equal(5, lu.Determinant, 1e-14);
        Assert.False(lu.IsSingular);
    }

    [Fact]
    public void Solve_WhenUsedTwice_AnswersEachRightHandSide()
    {
        //  x +  y +  z = 6      5 + 3 - 2 = 6          1 + 1 + 1 = 3
        //      2y + 5z = -4     6 - 10    = -4         2 + 5     = 7
        // 2x + 5y -  z = 27     10 + 15 + 2 = 27       2 + 5 - 1 = 6
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1, 1, 1], [0, 2, 5], [2, 5, -1]]));

        AssertClose([5, 3, -2], lu.Solve(Vector<double>.From([6, -4, 27])), 1e-13);
        AssertClose([1, 1, 1], lu.Solve(Vector<double>.From([3, 7, 6])), 1e-13);
    }

    [Fact]
    public void Solve_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        var lu = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));
        double[] array = [5, 10];
        Vector<double> none = null!;

        AssertClose([1, 3], lu.Solve(array), 1e-14);
        AssertClose([1, 3], lu.Solve([5, 10]), 1e-14);
        AssertClose([1, 3], lu.Solve(Vector<double>.From(array)), 1e-14);
        Assert.Throws<ArgumentNullException>(() => lu.Solve(none));
    }

    [Fact]
    public void Solve_WhenGivenAMatrix_AnswersEachColumn()
    {
        // two coffees and a cake cost 8, and a coffee and three cakes cost 9, so a coffee is 3 and a cake is 2
        // last year it was 7 and 11, for 2 and 3
        var lu = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));

        AssertClose(
            Matrix<double>.From([[3, 2], [2, 3]]), lu.Solve(Matrix<double>.From([[8, 7], [9, 11]])), 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenTheIdentity_FindsTheInverse()
    {
        // [2, 1; 1, 3] * [3, -1; -1, 2] = [5, 0; 0, 5]
        var lu = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));

        AssertClose(
            Matrix<double>.From([[0.6, -0.2], [-0.2, 0.4]]), lu.Solve(Matrix<double>.Identity(2)), 1e-15);
    }

    [Fact]
    public void Solve_WhenOneColumnHasNoAnswer_Throws()
    {
        // the first column grows by 1.1 at each step, and the second stays at 1, where the error takes over. See
        // Solve_WhenRoundingErrorsGrow_LooksAtTheAnswerAndNotOnlyAtTheMatrix
        var lu = Lu<double>.Factorize(Matrix<double>.Create(400, 400, (i, j) => i == j ? 1 : i == j + 1 ? -1.1 : 0));

        Assert.Throws<CalculationException>(
            () => lu.Solve(Matrix<double>.Create(400, 2, (t, j) => t == 0 ? 1 : -0.1 * j)));
    }

    [Fact]
    public void Solve_WhenThereAreNoColumns_GivesNone()
    {
        var x = Lu<double>.Factorize(Matrix<double>.Identity(3)).Solve(new Matrix<double>(3, 0));

        Assert.Equal((3, 0), (x.Rows, x.Columns));
    }

    [Fact]
    public void Factorize_WhenTheFirstEntryIsZero_SwapsTheRows()
    {
        // 2y = 4 and 3x + y = 5, so y = 2 and x = 1
        // swapped, the pivots are 3 and 2. One swap makes the determinant -6
        var lu = Lu<double>.Factorize(Matrix<double>.From([[0, 2], [3, 1]]));

        AssertClose([1, 2], lu.Solve(Vector<double>.From([4, 5])), 1e-14);
        Assert.Equal(-6, lu.Determinant, 1e-14);
    }

    [Fact]
    public void Factorize_WhenTheFirstEntryIsTiny_SwapsTheRows()
    {
        // 1e-20 * x + y = 1 and x + y = 2, so x and y are both 1 to within rounding. The pivot 1e-20 would give x = 0
        // the determinant is 1e-20 - 1, which rounds to -1
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1e-20, 1], [1, 1]]));

        AssertClose([1, 1], lu.Solve(Vector<double>.From([1, 2])), 1e-14);
        Assert.Equal(-1, lu.Determinant, 1e-14);
    }

    [Theory]
    [InlineData(0, 1, 2, 1)]
    [InlineData(1, 0, 2, -1)]
    [InlineData(1, 2, 0, 1)] // two swaps
    [InlineData(2, 1, 0, -1)]
    public void Factorize_WhenGivenAPermutation_PutsTheValuesBack(int first, int second, int third, double sign)
    {
        // row i has a single 1, in column places[i], so equation i says x[places[i]] = b[i]
        int[] places = [first, second, third];
        var lu = Lu<double>.Factorize(Matrix<double>.Create(3, 3, (i, j) => j == places[i] ? 1 : 0));

        var x = lu.Solve(Vector<double>.From([10, 20, 30]));

        Assert.Equal([10, 20, 30], places.Select(place => x[place]));
        Assert.Equal(sign, lu.Determinant);
    }

    [Theory]
    [InlineData(new double[] { 0, 0, 0, 0, 0, 0, 0, 0, 0 })]
    [InlineData(new double[] { 1, 2, 3, 0, 0, 0, 4, 5, 7 })]
    [InlineData(new double[] { 1, 0, 2, 3, 0, 4, 5, 0, 7 })] // no equation contains the second unknown
    [InlineData(new double[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 })] // row 2 is 2 * row 1 - row 0
    [InlineData(new double[] { 0.1, 0.1, 0.2, 0.6, 0.7, 0.1, 0.7, 0.8, 0.3 })] // row 0 + row 1, but only to rounding
    public void Factorize_WhenRowsAreLinearlyDependent_GivesAZeroDeterminantAndNoAnswer(double[] entries)
    {
        var lu = Lu<double>.Factorize(Matrix<double>.Create(3, 3, (i, j) => entries[3 * i + j]));

        Assert.True(lu.IsSingular);
        Assert.Equal(0, lu.Determinant, 1e-15);

        var error = Assert.Throws<CalculationException>(() => lu.Solve(Vector<double>.From([1, 2, 3])));
        Assert.Contains("singular", error.Message);
    }

    [Fact]
    public void Solve_WhenManyAnswersFit_DoesNotPickOne()
    {
        // 1 - 2 * 2 + 3 = 0, 4 - 2 * 5 + 6 = 0 and 7 - 2 * 8 + 9 = 0, so [1, -2, 1] fits as well as [0, 0, 0]
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]));

        Assert.Throws<CalculationException>(() => lu.Solve(Vector<double>.From([0, 0, 0])));
    }

    [Fact]
    public void Factorize_WhenNearlySingular_StillAnswers()
    {
        // [1 2 3; 4 5 6; 7 8 9] has determinant 0. Adding d to the 9 adds d * (1 * 5 - 2 * 4) = -3 * d
        // each row adds up to its value in b, so x = [1, 1, 1]
        // d is about 1e-6, so expect to lose about 6 of the 16 digits
        var d = Math.Pow(2, -20);
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9 + d]]));

        AssertClose([1, 1, 1], lu.Solve(Vector<double>.From([6, 15, 24 + d])), 1e-8);
        Assert.Equal(-3, lu.Determinant / d, 1e-8);
    }

    [Fact]
    public void Solve_WhenTheMatrixIsBadlyConditioned_FindsTheLastDigits()
    {
        // on each, rounding b - A * x to one double left between 5 and 13 digits
        var random = new Random(3);
        for (var n = 3; n <= 9; n++)
        {
            // sin(1), sin(2) and so on are far from whole, so no step is exact by luck
            var b = Vector<double>.Create(n, i => Math.Sin(i + 1));
            AssertExact(Matrix<double>.Create(n, n, (i, j) => 1.0 / (i + j + 1)), b); // Hilbert
            AssertExact(Matrix<double>.Create(n, n, (i, j) => Math.Pow(i + 1, j)), b); // powers of 1 to n

            // the last row is the sum of the first two, but for its last entry
            var a = Matrix<double>.Create(n, n, (_, _) => random.Next(-9, 10) * 1e8);
            for (var j = 0; j < n; j++) a[n - 1, j] = a[0, j] + a[1, j] + (j == n - 1 ? 1 : 0);
            if (n > 3) AssertExact(a, b);
        }
    }

    [Fact]
    public void Solve_WhenTheFirstAnswerIsRight_LeavesItRight()
    {
        // elimination is exact here but for the last digit. Taking the rounding error of b - A * x for something that
        // x misses then moved it by 6e-12
        var a = Matrix<double>.From(
        [
            [-49152, -98304, -32768, -81920], [131072, -65536, -16384, -81920], [16384, 98304, -32768, 32768],
            [81920, -163840, -49152, -163839],
        ]);

        // -0.974609375 * -49152 + 3.241485595703125 * -98304 + 4.2374267578125 * -32768 + 5 * 81920 = 1
        Assert.Equal(
            [-0.974609375, 3.241485595703125, 4.2374267578125, -5],
            Lu<double>.Factorize(a).Solve([1, -4, -9, -8]).ToArray());
    }

    [Fact]
    public void Solve_ForEveryTypeOfNumber_FindsTheLastDigits()
    {
        // as doubles these are exact, so each type is asked for its own rounding of the same answer
        AssertExact(Matrix<float>.Create(4, 4, (i, j) => 1f / (i + j + 1)), Vector<float>.From([1, 2, -3, 1]));
        AssertExact(
            Matrix<Half>.From([[(Half)1, (Half)0.9], [(Half)0.9, (Half)0.9]]), Vector<Half>.From([Half.One, Half.Pi]));

        // (p + qi)(u + vi) = (pu - qv) + (pv + qu)i, so a complex system is a real one with twice the unknowns
        var a = Matrix<Complex>.Create(5, 5, (i, j) => new Complex(1.0 / (i + j + 1), 1.0 / (i + 2 * j + 2)));
        var b = Vector<Complex>.Create(5, i => new Complex(Math.Sin(i + 1), Math.Cos(i)));
        var expected = SolveExactly(
            Matrix<double>.Create(10, 10, (i, j) => (i < 5, j < 5) switch
            {
                (true, false) => -a[i, j - 5].Imaginary,
                (false, true) => a[i - 5, j].Imaginary,
                _ => a[i % 5, j % 5].Real,
            }),
            Vector<double>.Create(10, i => i < 5 ? b[i].Real : b[i - 5].Imaginary));

        var x = Lu<Complex>.Factorize(a).Solve(b);

        double[] parts = [.. x.ToArray().Select(z => z.Real), .. x.ToArray().Select(z => z.Imaginary)];
        AssertSmallError(expected, parts, 0.6 * Rounding.MachineEpsilon<double>());
    }

    [Fact]
    public void Solve_WhenNotOneDigitIsCertain_Throws()
    {
        // (k + 1) * x + k * y = 1 and k * x + (k - 1) * y = 2 have the answer x = k + 1 and y = -(k + 2)
        // the determinant is (k^2 - 1) - k^2 = -1. For k = 1e7, that 1 is the 15th digit of k^2, and a double has 16
        var thousand = Lu<double>.Factorize(Matrix<double>.From([[1001, 1000], [1000, 999]]));
        var tenMillion = Lu<double>.Factorize(Matrix<double>.From([[1e7 + 1, 1e7], [1e7, 1e7 - 1]]));
        var b = Vector<double>.From([1, 2]);

        AssertClose([1001, -1002], thousand.Solve(b), 1e-6);
        Assert.Throws<CalculationException>(() => tenMillion.Solve(b));
    }

    [Fact]
    public void Solve_WhenRoundingErrorsGrow_LooksAtTheAnswerAndNotOnlyAtTheMatrix()
    {
        // x_0 = b_0 and x_t = 1.1 * x_{t-1} + b_t, so an error at the start is 1.1^399 = 3e16 times larger at the end
        var lu = Lu<double>.Factorize(Matrix<double>.Create(400, 400, (i, j) => i == j ? 1 : i == j + 1 ? -1.1 : 0));

        // x_t = 1.1^t grows just as fast, so its error stays small beside it
        var growing = lu.Solve(Vector<double>.Create(400, t => t == 0 ? 1 : 0));
        Assert.Equal(1, growing[399] / Math.Pow(1.1, 399), 1e-12);

        // x_t = 1.1 * 1 - 0.1 = 1 stays where it is, and the error takes over
        var error = Assert.Throws<CalculationException>(
            () => lu.Solve(Vector<double>.Create(400, t => t == 0 ? 1 : -0.1)));
        Assert.Contains("Rounding can change this answer", error.Message);

        // the same in a unit that makes every number in b and x tiny
        Assert.Throws<CalculationException>(
            () => lu.Solve(Vector<double>.Create(400, t => t == 0 ? 1e-20 : -1e-21)));
    }

    [Fact]
    public void Solve_WhenTheAnswerIsExactByLuck_StillThrows()
    {
        // x_t = 2 * x_{t-1} - 1 stays at 1, and whole numbers leave no rounding error at all
        // but if the 2 or the 1 had been rounded, the error would be 2^59 times larger at the end
        var lu = Lu<double>.Factorize(Matrix<double>.Create(60, 60, (i, j) => i == j ? 1 : i == j + 1 ? -2 : 0));

        Assert.Throws<CalculationException>(() => lu.Solve(Vector<double>.Create(60, t => t == 0 ? 1 : -1)));
    }

    [Fact]
    public void Solve_WhenEliminationDoublesTheLastColumn_GetsTheLostDigitsBack()
    {
        // Wilkinson's matrix for 4 rows is [1, 0, 0, 1; -1, 1, 0, 1; -1, -1, 1, 1; -1, -1, -1, 1]
        // adding each row to those below makes the last column 1, 2, 4, 8, and 2^59 for 60 rows, which has more digits
        // than a double. The digits of b are lost beside it, so the first answer is wrong by 1. The matrix itself is
        // harmless, so solving again for what is left finds them
        var a = Matrix<double>.Create(60, 60, (i, j) => i == j || j == 59 ? 1 : i > j ? -1 : 0);
        var b = Vector<double>.Create(60, i => Math.Sin(i + 1));

        AssertClose(b.AsSpan(), a * Lu<double>.Factorize(a).Solve(b), 1e-13);
    }

    [Fact]
    public void Solve_WhenAnUnknownIsZero_FindsIt()
    {
        // p * x = 0 and q * x + y = 7, so y = 7. If q is larger than p, elimination leaves the rounding error of the 7
        // in x
        for (var p = 1; p <= 9; p++)
        {
            for (var q = 1; q <= 9; q++)
            {
                var x = Lu<double>.Factorize(Matrix<double>.From([[p, 0], [q, 1]])).Solve(Vector<double>.From([0, 7]));

                Assert.Equal(0, x[0], 1e-30);
                Assert.Equal(7, x[1], 1e-14);
            }
        }
    }

    [Fact]
    public void Solve_WhenAnUnknownIsFarBelowTheOthers_StillFindsItsDigits()
    {
        // x = 1e-17 and 3x + y = 7. The rounding error of the 7 is 100 times larger than x
        var x = Lu<double>.Factorize(Matrix<double>.From([[1, 0], [3, 1]])).Solve(Vector<double>.From([1e-17, 7]));

        Assert.Equal(1, x[0] / 1e-17, 1e-10);
        Assert.Equal(7, x[1], 1e-15);
    }

    [Fact]
    public void Solve_WhenAnUnknownIsFarTooSmallToFind_DoesNotSayThatItIsLost()
    {
        // x = 1e-40 and 3x + y = 7. The rounding error of the 7 leaves about 1e-32 in x, and Solve does not say so
        var x = Lu<double>.Factorize(Matrix<double>.From([[1, 0], [3, 1]])).Solve(Vector<double>.From([1e-40, 7]));

        Assert.NotEqual(1, x[0] / 1e-40, 0.1);
        AssertClose([0, 7], x, 1e-15);
    }

    [Fact]
    public void Solve_WhenAZeroInBIsOnlyRounding_StillAnswers()
    {
        // x + y = 7 and x - y = -7 give x = 0, and 2x + z = 0 gives z = 0. But 0.1 + 0.2 - 0.3 is 5.6e-17 in doubles
        var a = Matrix<double>.From([[1, 1, 0], [1, -1, 0], [2, 0, 1]]);

        AssertClose([0, 7, 0], Lu<double>.Factorize(a).Solve(Vector<double>.From([7, -7, 0.1 + 0.2 - 0.3])), 1e-15);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Solve_WhenPartOfTheSystemIsAtRest_GivesZerosThere(double unit)
    {
        // whole numbers, where half of the unknowns depend only on zeros in b, with rows and unknowns in any order
        // and in any units
        var random = new Random(6);
        for (var trial = 0; trial < 300; trial++)
        {
            int[] rows = [0, 1, 2, 3, 4, 5];
            int[] columns = [0, 1, 2, 3, 4, 5];
            random.Shuffle(rows);
            random.Shuffle(columns);
            var units = Vector<double>.Create(6, _ => Math.Pow(unit, random.NextDouble() - 0.5));
            var a = Matrix<double>.Create(6, 6, (i, j) =>
                rows[i] < 3 && columns[j] >= 3 ? 0 : random.Next(-9, 10) + (rows[i] == columns[j] ? 40 : 0));
            var expected = Vector<double>.Create(6, j => columns[j] < 3 ? 0 : random.Next(1, 10));

            var x = Lu<double>.Factorize(Matrix<double>.Create(6, 6, (i, j) => a[i, j] / units[j]))
                .Solve(a * expected);

            AssertClose(expected.AsSpan(), Vector<double>.Create(6, j => x[j] / units[j]), 1e-13);
        }
    }

    [Fact]
    public void Solve_WhenTwoErrorsCancel_StillThrows()
    {
        // only the 1e-14 can tell x from y, and rounding the 12 in its row moves y by a half
        // the errors of x and y cancel, so an estimate that starts from [1, 1, 1] does not see them
        var a = Matrix<double>.From([[0, 1e-14, 4], [4, 4, 0], [0, 0, -1]]);
        var lu = Lu<double>.Factorize(a);

        Assert.False(lu.IsSingular);
        Assert.Throws<CalculationException>(() => lu.Solve(a * [1, 2, 3]));
    }

    [Fact]
    public void Solve_WhenARecurrenceIsUnstable_Throws()
    {
        // x_0 = 1, x_1 = x_0 / 3 and x_t = 10 / 3 * x_{t-1} - x_{t-2} gives 1, 1/3, 1/9 and so on
        // 3^t fits that rule as well, so the error of storing 10 / 3 grows three times larger with every step
        var lu = Lu<double>.Factorize(Matrix<double>.Create(40, 40, (i, j) => (i - j) switch
        {
            0 => 1,
            1 => i == 1 ? -1.0 / 3 : -10.0 / 3,
            2 => 1,
            _ => 0,
        }));

        Assert.False(lu.IsSingular);
        Assert.Throws<CalculationException>(() => lu.Solve(Vector<double>.Create(40, t => t == 0 ? 1 : 0)));
    }

    [Fact]
    public void Solve_WhenItsCorrectionsDoNotShrink_StopsBeforeTheLimit()
    {
        // the recurrence above for 100 terms, where each correction is as wrong as the last. Every step makes a few
        // vectors, so the memory counts the steps: 1 for the identity, and 2 here. All 20 would take 3 times as much
        var unstable = Lu<double>.Factorize(Matrix<double>.Create(100, 100, (i, j) => (i - j) switch
        {
            0 => 1,
            1 => i == 1 ? -1.0 / 3 : -10.0 / 3,
            2 => 1,
            _ => 0,
        }));
        var settled = Lu<double>.Factorize(Matrix<double>.Identity(100));
        var b = Vector<double>.Create(100, t => t == 0 ? 1 : 0);

        var refused = CountBytes(() => Assert.Throws<CalculationException>(() => unstable.Solve(b)));
        var answered = CountBytes(() => settled.Solve(b));

        Assert.True(refused < 2 * answered, $"{refused} bytes, and {answered} for one step");

        static long CountBytes(Action solve)
        {
            solve(); // what only the first call needs does not count
            var before = GC.GetAllocatedBytesForCurrentThread();
            solve();
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }
    }

    [Fact]
    public void Solve_WhenAColumnIsACopy_Throws()
    {
        // only the sum of the two unknowns is known
        var random = new Random(3);
        var a = Matrix<double>.Create(8, 8, (_, _) => random.NextDouble() - 0.5);
        for (var i = 0; i < 8; i++)
        {
            a[i, 6] = a[i, 1];
        }

        Assert.Throws<CalculationException>(() => Lu<double>.Factorize(a).Solve(a.Column(0)));
    }

    [Theory]
    [InlineData(1e-20)]
    [InlineData(1e20)]
    public void Solve_WhenUnitsChange_GivesTheSameAnswerInThoseUnits(double unit)
    {
        // 2x + y = 5 and x + 3y = 10, so x = 1 and y = 3
        // first the second equation is in another unit, and then y is
        var equation = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [unit, 3 * unit]]));
        var unknown = Lu<double>.Factorize(Matrix<double>.From([[2, unit], [1, 3 * unit]]));

        AssertClose([1, 3], equation.Solve(Vector<double>.From([5, 10 * unit])), 1e-14);
        var x = unknown.Solve(Vector<double>.From([5, 10]));
        AssertClose([1, 3], Vector<double>.From([x[0], x[1] * unit]), 1e-14);
    }

    [Fact]
    public void Solve_WhenAnotherUnknownIsHuge_DoesNotSayThatTheOthersAreLost()
    {
        // the steps of 1.1 * 1 - 0.1 = 1 again, and one more equation that says x_400 = 1e20
        // an error of 5 is nothing beside that, so this is the limit of Solve. Without x_400 it throws
        var lu = Lu<double>.Factorize(
            Matrix<double>.Create(401, 401, (i, j) => i == j ? 1 : i == j + 1 && i < 400 ? -1.1 : 0));

        var x = lu.Solve(Vector<double>.Create(401, t => t switch { 0 => 1, 400 => 1e20, _ => -0.1 }));

        Assert.Equal(1e20, x[400]);
        Assert.NotEqual(1, x[399], 0.1);
    }

    [Fact]
    public void Solve_WhenEquationsAreSeparate_DoesNotCompareTheirSizes()
    {
        // x = 1 and 1e-20 * y = 1
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1, 0], [0, 1e-20]]));

        var x = lu.Solve(Vector<double>.From([1, 1]));

        Assert.False(lu.IsSingular);
        AssertClose([1, 1], Vector<double>.From([x[0], x[1] * 1e-20]), 1e-15);
    }

    [Fact]
    public void Factorize_WhenTheDiagonalIsSmall_PicksThePivotsThatKeepTheDigits()
    {
        // a pivot 500 times smaller than an entry below it makes the rounding errors up to 500 times larger, and again
        // in the next column
        var random = new Random(4);
        var a = Matrix<double>.Create(60, 60, (i, j) => (random.NextDouble() - 0.5) * (i == j ? 0.002 : 1));
        var b = a * Vector<double>.Create(60, _ => 1);

        var x = Lu<double>.Factorize(a).Solve(b);

        Assert.True((a * x - b).Norm < 1e-12);
    }

    [Theory]
    [InlineData(0.1, 0)] // 1e-400 is too small to store
    [InlineData(10, double.PositiveInfinity)]
    public void Determinant_WhenItCannotBeStored_DoesNotStopSolve(double entry, double expected)
    {
        var lu = Lu<double>.Factorize(Matrix<double>.Identity(400) * entry);

        var x = lu.Solve(Vector<double>.Create(400, _ => entry));

        Assert.Equal(expected, lu.Determinant);
        Assert.False(lu.IsSingular);
        Assert.All(x.AsSpan().ToArray(), value => Assert.Equal(1, value, 1e-15));
    }

    [Fact]
    public void Solve_WhenAnUnknownIsInTinyUnits_IsNotTakenForSingular()
    {
        // x + 1e-20 * y = 3 and x - 1e-20 * y = 1, so x = 2 and y = 1e20
        var lu = Lu<double>.Factorize(Matrix<double>.From([[1, 1e-20], [1, -1e-20]]));

        var x = lu.Solve(Vector<double>.From([3, 1]));

        AssertClose([2, 1], Vector<double>.From([x[0], x[1] * 1e-20]), 1e-14);
    }

    [Fact]
    public void Factorize_WhenGivenRandomWholeNumbers_AgreesWithCramersRule()
    {
        // whole numbers make the reference exact, because it only adds and multiplies until the last division
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            var n = 1 + trial % 6;
            var a = Matrix<double>.Create(n, n, (_, _) => random.Next(-9, 10));
            var b = Vector<double>.Create(n, _ => random.Next(-9, 10));
            var determinant = ExactDeterminant(a);

            var lu = Lu<double>.Factorize(a);

            Assert.Equal(determinant, lu.Determinant, 1e-8);
            Assert.Equal(determinant == 0, lu.IsSingular);
            if (determinant != 0) AssertClose(CramersRule(a, b, determinant), lu.Solve(b), 1e-10);
        }
    }

    [Fact]
    public void Solve_WhenThereAreManyEquations_SatisfiesThemAll()
    {
        var random = new Random(2);
        var a = Matrix<double>.Create(100, 100, (_, _) => random.NextDouble() - 0.5);
        var b = Vector<double>.Create(100, _ => random.NextDouble() - 0.5);

        var x = Lu<double>.Factorize(a).Solve(b);

        Assert.True((a * x - b).Norm < 1e-11);
    }

    [Fact]
    public void Factorize_WhenGivenFloats_UsesTheRoundingErrorOfAFloat()
    {
        // row 2 is row 0 + row 1, but a float leaves about 7e-7 where the last pivot should be 0
        var a = Matrix<float>.From([[1, 1, 1], [2, 1, 6], [3, 2, 7]]);
        Assert.True(Lu<float>.Factorize(a).IsSingular);

        // the determinant was 0, so adding 1 to the 7 makes it 1 * 1 - 1 * 2 = -1
        a[2, 2] = 8;
        var lu = Lu<float>.Factorize(a);
        var x = lu.Solve(Vector<float>.From([3, 9, 13]));

        Assert.Equal(-1, lu.Determinant, 1e-4f);
        Assert.All(x.AsSpan().ToArray(), value => Assert.Equal(1, value, 1e-4f));
    }

    [Fact]
    public void Solve_WhenFloatsLoseEveryDigit_Throws()
    {
        // k = 1000 as above, where a double keeps 9 digits. A float has only 7, and k^2 uses them all
        var lu = Lu<float>.Factorize(Matrix<float>.From([[1001, 1000], [1000, 999]]));

        Assert.Throws<CalculationException>(() => lu.Solve(Vector<float>.From([1, 2])));
    }

    [Fact]
    public void Solve_WhenTheMatrixChangesAfterwards_StillAnswersForTheOldOne()
    {
        var a = Matrix<double>.From([[2, 1], [1, 3]]);
        var lu = Lu<double>.Factorize(a);
        a[0, 0] = 100;

        AssertClose([1, 3], lu.Solve(Vector<double>.From([5, 10])), 1e-14);
    }

    [Fact]
    public void Solve_WhenThereAreNoEquations_GivesAnEmptyAnswer()
    {
        var lu = Lu<double>.Factorize(new Matrix<double>(0, 0));

        Assert.Equal(0, lu.Solve(new Vector<double>(0)).Length);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<double>.From([[2, 1], [1, 3]]);

        Lu<double>.Factorize(a);

        AssertRows(a, [2, 1], [1, 3]);
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 2)]
    public void Factorize_WhenMatrixIsNotSquare_ThrowsArgumentException(int rows, int columns)
    {
        Assert.Throws<ArgumentException>("a", () => Lu<double>.Factorize(new Matrix<double>(rows, columns)));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var error = Assert.Throws<ArgumentException>(
            "a", () => Lu<double>.Factorize(Matrix<double>.From([[1, 2], [value, 3]])));

        Assert.Contains("(1, 0)", error.Message);
    }

    [Fact]
    public void Solve_WhenGivenWrongNumberOfValues_ThrowsArgumentException()
    {
        var lu = Lu<double>.Factorize(Matrix<double>.Identity(2));

        Assert.Throws<ArgumentException>("b", () => lu.Solve(new Vector<double>(3)));
        var error = Assert.Throws<ArgumentException>("b", () => lu.Solve(new Matrix<double>(3, 2)));
        Assert.Contains("Expected 2 rows, but got 3", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Solve_WhenAValueIsNotFinite_NamesItsPosition(double value)
    {
        var lu = Lu<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));

        var error = Assert.Throws<ArgumentException>("b", () => lu.Solve(Vector<double>.From([5, value])));

        Assert.Contains($"b[1] is {value}", error.Message);

        var inMatrix = Assert.Throws<ArgumentException>(
            "b", () => lu.Solve(Matrix<double>.From([[5, 1, 2], [3, 4, value]])));
        Assert.Contains($"(1, 2) is {value}", inMatrix.Message);
    }

    /// <summary>Checks that the error is little more than rounding the largest unknown once.</summary>
    private static void AssertExact<T>(Matrix<T> a, Vector<T> b) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        var expected = SolveExactly(
            Matrix<double>.Create(a.Rows, a.Columns, (i, j) => double.CreateChecked(a[i, j])),
            Vector<double>.Create(b.Length, i => double.CreateChecked(b[i])));

        var x = Lu<T>.Factorize(a).Solve(b);

        AssertSmallError(
            expected,
            x.ToArray().Select(value => double.CreateChecked(value)).ToArray(),
            0.6 * double.CreateChecked(Rounding.MachineEpsilon<T>()));
    }

    private static void AssertSmallError(Fraction[] expected, double[] actual, double share)
    {
        var error = expected.Zip(actual, (x, y) => Math.Abs((x - (Fraction)y).ToDouble())).Max();
        var largest = expected.Max(x => Math.Abs(x.ToDouble()));
        Assert.True(error <= share * largest, $"{error} of {largest}");
    }

    /// <summary>Elimination in fractions, which round nothing.</summary>
    private static Fraction[] SolveExactly(Matrix<double> a, Vector<double> b)
    {
        var n = b.Length;
        var rows = Enumerable.Range(0, n)
            .Select(i => a.Row(i).ToArray().Append(b[i]).Select(value => (Fraction)value).ToArray())
            .ToArray();
        for (var k = 0; k < n; k++)
        {
            var pivot = Array.FindIndex(rows, k, row => row[k] != 0);
            (rows[k], rows[pivot]) = (rows[pivot], rows[k]);
            foreach (var row in rows.Where(row => row != rows[k]))
            {
                var multiple = row[k] / rows[k][k];
                for (var j = k; j <= n; j++) row[j] -= multiple * rows[k][j];
            }
        }

        return [.. rows.Select((row, k) => row[n] / row[k])];
    }

    /// <summary>x_j is det(A with column j replaced by b) / det(A).</summary>
    private static double[] CramersRule(Matrix<double> a, Vector<double> b, double determinant)
    {
        var x = new double[b.Length];
        for (var j = 0; j < x.Length; j++)
        {
            var replaced = Matrix<double>.Create(
                a.Rows, a.Columns, (row, column) => column == j ? b[row] : a[row, column]);
            x[j] = ExactDeterminant(replaced) / determinant;
        }

        return x;
    }

    /// <summary>
    /// Goes along row 0, and multiplies each entry by the determinant of what is left without its row and column.
    /// The signs go +, -, +, and so on.
    /// </summary>
    private static double ExactDeterminant(Matrix<double> a)
    {
        if (a.Rows == 0) return 1;

        var sum = 0.0;
        for (var j = 0; j < a.Columns; j++)
        {
            var rest = Matrix<double>.Create(
                a.Rows - 1, a.Columns - 1, (row, column) => a[row + 1, column < j ? column : column + 1]);
            sum += (j % 2 == 0 ? 1 : -1) * a[0, j] * ExactDeterminant(rest);
        }

        return sum;
    }
}
