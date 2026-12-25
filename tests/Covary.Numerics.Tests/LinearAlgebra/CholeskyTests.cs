using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.HardMatrices;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class CholeskyTests
{
    [Fact]
    public void Factorize_WhenGivenWorkedExample_ReturnsExpectedL()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2, 2], [2, 5, 3], [2, 3, 6]]));

        AssertClose(Matrix<double>.From([[2, 0, 0], [1, 2, 0], [1, 1, 2]]), c.Lower, 1e-14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(63)] // one block has 64 columns
    [InlineData(64)]
    [InlineData(65)]
    [InlineData(200)]
    public void Factorize_WhenMatrixHasSeveralBlocks_AgreesWithThePlainFormula(int size)
    {
        var a = PositiveDefinite(size);
        var expected = PlainLower(a);

        var c = Cholesky<double>.Factorize(a);

        AssertClose(expected, c.Lower, 1e-13);
        Assert.Equal(2 * expected.Diagonal().AsSpan().ToArray().Sum(Math.Log), c.LogDeterminant, 1e-10);
        AssertClose(PositiveDefinite(size), a, 0); // a itself has not changed
    }

    [Fact]
    public void Factorize_WhenValuesAreFloats_AgreesWithDoubles()
    {
        const int Size = 130;
        var a = PositiveDefinite(Size);

        var c = Cholesky<float>.Factorize(Matrix<float>.Create(Size, Size, (i, j) => (float)a[i, j]));

        AssertClose(PlainLower(a), Matrix<double>.Create(Size, Size, (i, j) => c.Lower[i, j]), 1e-5);
    }

    [Fact]
    public void Lower_WhenTheCallerChangesIt_LeavesTheSolutionsAsTheyWere()
    {
        // 4x + 2y = 8 and 2x + 10y = 22, so x = 1 and y = 2
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 10]]));

        c.Lower[0, 0] = 100;

        AssertClose([1, 2], c.Solve(Vector<double>.From([8, 22])), 1e-15);
        Assert.Same(c.Lower, c.Lower); // a copy at every read would make a loop over the entries very slow
    }

    [Fact]
    public void LogDeterminant_WhenGivenWorkedExample_ReturnsLogOfOriginalDeterminant()
    {
        // the determinant is 4 * 3 - 2 * 2 = 8
        var a = Matrix<double>.From([[4, 2], [2, 3]]);

        var c = Cholesky<double>.Factorize(a);

        Assert.Equal(Math.Log(8), c.LogDeterminant, precision: 12);
    }

    [Fact]
    public void LogDeterminant_WhenDeterminantOverflows_ReturnsFiniteValue()
    {
        // the determinant is 1e200^2 = 1e400, and the largest double is about 1.8e308
        var a = Matrix<double>.Identity(2) * 1e200;

        var c = Cholesky<double>.Factorize(a);

        Assert.Equal(400 * Math.Log(10), c.LogDeterminant, precision: 10);
    }

    [Fact]
    public void TryFactorize_WhenMatrixIsPositiveDefinite_ReturnsTrueWithFactorization()
    {
        var a = Matrix<double>.From([[4, 2], [2, 3]]);

        Assert.True(Cholesky<double>.TryFactorize(a, out var c));
        Assert.Equal(Math.Log(8), c.LogDeterminant, precision: 12);
    }

    [Fact]
    public void SolveLower_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // L = [2 0 0; 1 2 0; 1 1 2], and 2 * 4 = 8, 4 + 2 * 3 = 10 and 4 + 3 + 2 * 2 = 11
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2, 2], [2, 5, 3], [2, 3, 6]]));

        AssertClose([4, 3, 2], c.SolveLower(Vector<double>.From([8, 10, 11])), 1e-14);
    }

    [Fact]
    public void SolveLower_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        // L = [2 0; 1 3], and 2 * 4 = 8 and 4 + 3 * 6 = 22
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 10]]));
        double[] array = [8, 22];

        AssertClose([4, 6], c.SolveLower(array), 1e-14);
        AssertClose([4, 6], c.SolveLower([8, 22]), 1e-14);
        AssertClose([4, 6], c.SolveLower(Vector<double>.From(array)), 1e-14);
    }

    [Fact]
    public void SolveLower_WhenGivenMatrix_SolvesEachColumn()
    {
        // L = [2 0; 1 3], so L * L^T = [4 2; 2 10]
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 10]]));

        // first column:  2 * z0 = 2 -> z0 = 1, then 1 * 1 + 3 * z1 = 4 -> z1 = 1
        // second column: 2 * z0 = 4 -> z0 = 2, then 1 * 2 + 3 * z1 = 8 -> z1 = 2
        var z = c.SolveLower(Matrix<double>.From([[2, 4], [4, 8]]));

        AssertClose(Matrix<double>.From([[1, 2], [1, 2]]), z, 1e-14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(13)]
    public void SolveLower_WhenGivenMatrix_AgreesWithSolvingOneVectorAtATime(int columns)
    {
        const int Size = 10;
        var a = PositiveDefinite(Size);
        var b = Matrix<double>.Create(Size, columns, (i, j) => Math.Sin(i + 3 * j));
        var c = Cholesky<double>.Factorize(a);

        var z = c.SolveLower(b);

        Assert.Equal(Size, z.Rows);
        Assert.Equal(columns, z.Columns);
        for (var column = 0; column < columns; column++)
        {
            AssertClose(c.SolveLower(b.Column(column)).AsSpan(), z.Column(column), 1e-13);
        }
    }

    [Fact]
    public void Solve_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // 4 + 2 + 2 = 8, 2 + 5 + 3 = 10 and 2 + 3 + 6 = 11
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2, 2], [2, 5, 3], [2, 3, 6]]));

        AssertClose([1, 1, 1], c.Solve(Vector<double>.From([8, 10, 11])), 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        // 4 * 1 + 2 * 2 = 8 and 2 * 1 + 10 * 2 = 22
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 10]]));
        double[] array = [8, 22];

        AssertClose([1, 2], c.Solve(array), 1e-14);
        AssertClose([1, 2], c.Solve([8, 22]), 1e-14);
        AssertClose([1, 2], c.Solve(Vector<double>.From(array)), 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenAMatrix_AnswersEachColumn()
    {
        // 4x + 2y = 8 and 2x + 10y = 22 give x = 1 and y = 2, and 14 and 16 give 3 and 1
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 10]]));

        AssertClose(
            Matrix<double>.From([[1, 3], [2, 1]]), c.Solve(Matrix<double>.From([[8, 14], [22, 16]])), 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenTheIdentity_FindsTheInverse()
    {
        var c = Cholesky<double>.Factorize(PositiveDefinite(10));

        AssertClose(c.Inverse(), c.Solve(Matrix<double>.Identity(10)), 1e-15);
    }

    [Fact]
    public void Solve_WhenThereAreNoColumns_GivesNone()
    {
        var x = Cholesky<double>.Factorize(Matrix<double>.Identity(3)).Solve(new Matrix<double>(3, 0));

        Assert.Equal((3, 0), (x.Rows, x.Columns));
    }

    [Fact]
    public void Solve_WhenMatrixHasSeveralBlocks_ReturnsKnownAnswer()
    {
        var a = PositiveDefinite(200);
        var x = Vector<double>.Create(200, i => Math.Sin(i));

        AssertClose(x.AsSpan(), Cholesky<double>.Factorize(a).Solve(a * x), 1e-13);
    }

    [Fact]
    public void Solve_WhenGivenVector_LeavesInputUnchanged()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 3]]));
        var b = Vector<double>.From([8, 10]);
        double[] array = [8, 10];

        c.Solve(b);
        c.Solve(array);
        c.SolveLower(array);

        AssertClose([8, 10], b, 0);
        Assert.Equal([8, 10], array);
    }

    [Fact]
    public void Inverse_WhenGivenWorkedExample_ReturnsExpectedInverse()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2, 2], [2, 5, 3], [2, 3, 6]]));

        var inverse = c.Inverse();

        // the cofactors divided by the determinant, which is 4 * 21 - 2 * 6 - 2 * 4 = 64
        AssertClose(Matrix<double>.From([[21, -6, -4], [-6, 20, -8], [-4, -8, 16]]) / 64, inverse, 1e-14);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(70)]
    public void Inverse_WhenComparedWithSolve_ReturnsSameColumns(int size)
    {
        var a = PositiveDefinite(size);
        var c = Cholesky<double>.Factorize(a);

        var inverse = c.Inverse();

        var identity = Matrix<double>.Identity(size);
        for (var column = 0; column < size; column++)
        {
            AssertClose(c.Solve(identity.Column(column)).AsSpan(), inverse.Column(column), 1e-13);
        }
    }

    [Fact]
    public void Inverse_WhenMatrixIsSymmetric_ReturnsExactlySymmetricInverse()
    {
        var inverse = Cholesky<double>.Factorize(PositiveDefinite(10)).Inverse();

        AssertClose(inverse, inverse.Transpose(), 0);
    }

    [Theory]
    [InlineData(2)] // 1 - 2^2 = -3 is left on the diagonal of row 1, and it has no root
    [InlineData(1e200)] // squaring the entry overflows
    public void Factorize_WhenMatrixIsNotPositiveDefinite_ThrowsCalculationException(double offDiagonal)
    {
        var a = Matrix<double>.From([[1, offDiagonal], [offDiagonal, 1]]);

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains("not positive definite (row 1)", error.Message);
    }

    [Fact]
    public void Factorize_WhenRoundingHidesASingularMatrix_ThrowsCalculationException()
    {
        // the second row is 5 times the first, but 1.75 - 0.35^2 / 0.07 rounds to 4e-16, which has a root
        var a = Matrix<double>.From([[0.07, 0.35], [0.35, 1.75]]);

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains("not positive definite (row 1), to within rounding", error.Message);
        Assert.False(Cholesky<double>.TryFactorize(a, out var c));
        Assert.Null(c);
    }

    [Fact]
    public void Factorize_WhenAMiddleRowIsDeterminedByAnother_NamesThatRow()
    {
        // a temperature in Celsius and in Fahrenheit, with variances of 1.45 and 1.8^2 * 1.45, and an independent value
        // rounding leaves the second about 6e-16 of its variance, so the last row does get its turn
        const double C = 1.45;
        var a = Matrix<double>.From([[C, 1.8 * C, 0], [1.8 * C, 1.8 * 1.8 * C, 0], [0, 0, 1e-9]]);

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains("(row 1), to within rounding", error.Message);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(63)] // both sides of the end of the first block
    [InlineData(64)]
    [InlineData(65)]
    public void TryFactorize_WhenTheLastVariableIsACopy_AlwaysReturnsFalse(int size)
    {
        // rounding leaves a little more than 0 in about half of these, so 20 of them would not all pass by luck
        for (var seed = 0; seed < 20; seed++)
        {
            var random = new Random(seed);
            var b = Matrix<double>.Create(size, size, (_, _) => random.NextDouble() - 0.5);
            for (var j = 0; j < size; j++) b[size - 1, j] = b[0, j];

            Assert.False(Cholesky<double>.TryFactorize(b * b.Transpose(), out _), $"seed {seed}");
        }
    }

    [Theory]
    [InlineData(18, false)]
    [InlineData(22, true)]
    public void TryFactorize_WhenCloseToTheLimit_RefusesWhereATenthCanBeRounding(int steps, bool expected)
    {
        // the condition number of [1, r; r, 1] is (1 + r) / (1 - r). With 1 - r = steps * epsilon, a relative error of
        // epsilon in the matrix can be 2 / steps in x, and that is a tenth at 20
        Assert.Equal(expected, IsAccepted<double>(1));
        Assert.Equal(expected, IsAccepted<float>(1));

        // a unit does not change what x means. 2^66 is about 1e20, and a power of 2 adds no rounding of its own
        Assert.Equal(expected, IsAccepted<double>(Math.Pow(2, 66)));
        Assert.Equal(expected, IsAccepted<double>(Math.Pow(2, -66)));

        bool IsAccepted<T>(double unit) where T : System.Numerics.IFloatingPointIeee754<T>
        {
            var r = T.One - T.CreateChecked(steps) * (T.BitIncrement(T.One) - T.One);
            var u = T.CreateChecked(unit);

            return Cholesky<T>.TryFactorize(Matrix<T>.From([[T.One, r * u], [r * u, u * u]]), out _);
        }
    }

    [Fact]
    public void Factorize_WhenScalesAreVeryDifferent_AcceptsAWellConditionedMatrix()
    {
        // correlations of a half, for deviations from 1e-140 to 1e140
        double[] deviations = [1e-140, 1e-20, 1, 1e20, 1e140];
        var a = Matrix<double>.Create(5, 5, (i, j) => (i == j ? 1 : 0.5) * deviations[i] * deviations[j]);

        // each row of correlations adds up to 3, so 3 * deviations is A * (1 / deviations)
        var x = Cholesky<double>.Factorize(a).Solve([.. deviations.Select(d => 3 * d)]);

        Assert.All(deviations, (d, i) => Assert.Equal(1, x[i] * d, 1e-14));
    }

    [Fact]
    public void TryFactorize_WhenValuesAreHalf_JudgesTheMatrixAndNotItsSize()
    {
        // a Half has 3 digits, and a condition number of 199 takes more than 2 of them
        Assert.False(Cholesky<Half>.TryFactorize(ToHalf(Matrix<double>.From([[1, 0.99], [0.99, 1]])), out _));
        Assert.True(Cholesky<Half>.TryFactorize(ToHalf(PositiveDefinite(100)), out _));

        static Matrix<Half> ToHalf(Matrix<double> a) =>
            Matrix<Half>.Create(a.Rows, a.Columns, (i, j) => (Half)a[i, j]);
    }

    [Fact]
    public void Factorize_WhenAnOverflowBecomesNaN_ThrowsCalculationException()
    {
        // l_{2,0} = 1e200 / 1e-150 is infinite, so l_{2,1} = 0 - infinity * 0 is NaN, and so is what is left of a_{2,2}
        // NaN is not below 0, so a check for that alone would let it through
        var a = Matrix<double>.From([[1e-300, 0, 1e200], [0, 1, 0], [1e200, 0, 1]]);

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains("not positive definite (row 2)", error.Message);
        Assert.False(Cholesky<double>.TryFactorize(a, out _));
    }

    [Theory]
    [InlineData(5)] // the first block of 64 columns, both sides of its end, the second block and the last
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(100)]
    [InlineData(199)]
    public void Factorize_WhenOneRowHasTooLittleVariance_NamesThatRow(int row)
    {
        // l_{r,r}^2 is what the rows above leave of a_{r,r}, so taking away a little more leaves less than 0
        var a = PositiveDefinite(200);
        var left = Math.Pow(PlainLower(a)[row, row], 2);
        a[row, row] -= 1.0001 * left;

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains($"(row {row})", error.Message);
    }

    [Theory]
    [InlineData(150, 3, double.NaN)] // in the first block of columns, but far below it
    [InlineData(150, 149, double.NaN)]
    [InlineData(199, 70, double.PositiveInfinity)]
    public void TryFactorize_WhenAnEntryOfALaterBlockIsNotFinite_ReturnsFalse(int row, int column, double value)
    {
        var a = PositiveDefinite(200);
        a[row, column] = value;

        Assert.False(Cholesky<double>.TryFactorize(a, out _));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var a = Matrix<double>.From([[1, 0], [value, 1]]);

        var error = Assert.Throws<ArgumentException>("a", () => Cholesky<double>.Factorize(a));

        Assert.Contains("(1, 0)", error.Message);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSymmetric_NamesTheEntries()
    {
        // the lower half alone is [4, 1; 1, 3], which is positive definite, but has other answers
        var a = Matrix<double>.From([[4, 0], [1, 3]]);

        var error = Assert.Throws<ArgumentException>("a", () => Cholesky<double>.Factorize(a));

        Assert.Contains("entry (1, 0) is 1, but (0, 1) is 0", error.Message);
        Assert.Throws<ArgumentException>("a", () => Cholesky<double>.TryFactorize(a, out _));
    }

    [Theory]
    [InlineData(0.999999, 0.999995)] // of [1, 2] the first gives [-166666, 166668], and its lower half [-99999, 100001]
    [InlineData(0.999995, 0.999999)]
    public void Factorize_WhenTheIgnoredHalfDecidesTheAnswer_Throws(double above, double below)
    {
        var a = Matrix<double>.From([[1, above], [below, 1]]);

        var error = Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));

        Assert.Contains("difference between its two halves", error.Message);
        Assert.Throws<CalculationException>(() => Cholesky<double>.TryFactorize(a, out _));
    }

    [Fact]
    public void Factorize_WhenTheHalvesOfALargeMatrixDifferInOneEntry_Throws()
    {
        // the same two values, among 98 that are independent
        var a = Matrix<double>.Identity(100);
        (a[98, 99], a[99, 98]) = (0.999999, 0.999995);

        Assert.Throws<CalculationException>(() => Cholesky<double>.Factorize(a));
    }

    [Theory]
    [InlineData(-9, true)]
    [InlineData(9, true)]
    [InlineData(11, false)]
    [InlineData(-11, false)]
    public void Factorize_WhenTheHalvesDiffer_RefusesWhereATenthOfXCanChange(int hundredths, bool expected)
    {
        // for [1, r + d; r, 1], (A - U)^-1 * U = d / (1 - r^2) * [0, 1; 0, -r], and that column adds up to d / (1 - r)
        Assert.Equal(expected, IsAccepted(1 - 1.0 / (1 << 15), 1));
        Assert.Equal(expected, IsAccepted(1 - 1.0 / (1 << 15), Math.Pow(2, -66))); // units do not count
        Assert.Equal(expected, IsAccepted(1 - 1f / (1 << 6), 1));

        bool IsAccepted<T>(T r, T unit) where T : System.Numerics.IFloatingPointIeee754<T>
        {
            var d = (T.One - r) * T.CreateChecked(hundredths / 100.0);
            var a = Matrix<T>.From([[T.One, (r + d) * unit], [r * unit, unit * unit]]);

            return Record.Exception(() => Cholesky<T>.Factorize(a)) is null;
        }
    }

    [Theory]
    [InlineData(1e2, 0)]
    [InlineData(1e6, 0)] // an inverse with 10 digits left is ordinary input
    [InlineData(1e8, 0)]
    [InlineData(1e9, 1)]
    [InlineData(3e9, 10)]
    public void Factorize_WhenGivenInverses_OnlyRefusesThoseWithAnUncertainAnswer(double condition, int leastRefused)
    {
        var refused = 0;
        for (var seed = 0; seed < 60; seed++)
        {
            var random = new Random(seed);
            var a = InverseByLu(CovarianceWithCondition(condition, 2 + seed % 9, random));
            var b = Vector<double>.Create(a.Rows, i => (random.NextDouble() - 0.5) * Math.Sqrt(a[i, i]));

            // the norm in full, and what Lu finds from both halves
            var lowerHalf = Matrix<double>.CreateSymmetric(a.Rows, (i, j) => a[i, j]);
            var change = InverseByLu(lowerHalf) * (a - lowerHalf);
            var norm = Enumerable.Range(0, a.Rows).Max(j => Enumerable.Range(0, a.Rows).Sum(
                i => Math.Abs(change[i, j]) * Math.Sqrt(a[i, i] / a[j, j])));
            var error = Record.Exception(() =>
            {
                var x = Cholesky<double>.Factorize(a).Solve(b);
                Assert.InRange(ShareOff(x, Lu<double>.Factorize(a).Solve(b), a), 0, 0.1);
            });

            if (error is null) continue;

            Assert.Contains("between its two halves", Assert.IsType<CalculationException>(error).Message);
            Assert.True(norm > 0.099, $"seed {seed} was refused, but its norm is only {norm}");
            refused++;
        }

        Assert.True(leastRefused == 0 ? refused == 0 : refused >= leastRefused, $"{refused} were refused");

        static double ShareOff(Vector<double> x, Vector<double> expected, Matrix<double> a) =>
            Enumerable.Range(0, x.Length).Sum(i => Math.Abs(x[i] - expected[i]) * Math.Sqrt(a[i, i])) /
            Enumerable.Range(0, x.Length).Sum(i => Math.Abs(expected[i]) * Math.Sqrt(a[i, i]));
    }

    [Fact]
    public void Factorize_WhenAnotherUnitIsFarLarger_StillNoticesThatItIsNotSymmetric()
    {
        // a difference of 1 is only 1e-12 of the largest entry, but the variances beside it are 4 and 3
        var a = Matrix<double>.From([[1e12, 0, 0], [0, 4, 0], [0, 1, 3]]);

        Assert.Throws<ArgumentException>("a", () => Cholesky<double>.Factorize(a));
    }

    [Fact]
    public void Factorize_WhenACalculationLostManyDigits_StillAcceptsTheMatrix()
    {
        // the inverse of a covariance is as useful as the covariance. 1 / (i + j + 1) for 7 rows has a condition number
        // of 5e8, so (i, j) and (j, i) of the inverse differ after about 8 digits
        var inverse = InverseByLu(Matrix<double>.Create(7, 7, (i, j) => 1.0 / (i + j + 1)));

        Assert.NotEqual(inverse[6, 5], inverse[5, 6]);

        // the inverse of the inverse starts with the 1 of a again. Two inverses lose 8 digits each, so a few are left
        Assert.Equal(1, Cholesky<double>.Factorize(inverse).Inverse()[0, 0], 0.02);
        Assert.Equal(7, PivotedCholesky<double>.Factorize((inverse + inverse.Transpose()) / 2, 1e-3).Rank);
        Assert.Equal(inverse.Trace(), SymmetricEigen<double>.Factorize(inverse).Values.AsSpan().ToArray().Sum(), 1);
        Assert.Equal(7, new MultivariateNormal(new Vector<double>(7), inverse).Mean.Length);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotSquare_ThrowsArgumentException()
    {
        // the shape is reported even if an entry is wrong too
        var a = Matrix<double>.From([[1, 2, double.NaN], [2, 1, 3]]);

        var error = Assert.Throws<ArgumentException>("a", () => Cholesky<double>.Factorize(a));

        Assert.Contains("must be square, but is 2 by 3", error.Message);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(double.NaN)]
    public void TryFactorize_WhenMatrixIsNotPositiveDefinite_ReturnsFalse(double offDiagonal)
    {
        var a = Matrix<double>.From([[1, offDiagonal], [offDiagonal, 1]]);

        Assert.False(Cholesky<double>.TryFactorize(a, out var c));
        Assert.Null(c);
    }

    [Fact]
    public void TryFactorize_WhenOnlyRoundingIsLeft_ReturnsFalse()
    {
        // a measurement can explain all of a covariance. What is left is rounding, which is not symmetric either
        var a = Matrix<double>.From([[1e-16, 3e-16], [-2e-16, 1e-16]]);

        Assert.False(Cholesky<double>.TryFactorize(a, out _));
    }

    [Theory]
    [InlineData(double.PositiveInfinity, 0, 1)] // first pivot
    [InlineData(1, 0, double.PositiveInfinity)] // last pivot
    [InlineData(1, double.PositiveInfinity, 1)] // below a finite pivot
    [InlineData(1, double.PositiveInfinity, double.PositiveInfinity)]
    [InlineData(1, 1e200, 1)] // squaring the entry overflows
    public void TryFactorize_WhenValuesAreNotFinite_ReturnsFalse(double first, double below, double last)
    {
        var a = Matrix<double>.From([[first, below], [below, last]]);

        Assert.False(Cholesky<double>.TryFactorize(a, out _));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 0)]
    [InlineData(1, 1)]
    [InlineData(2, 0)]
    [InlineData(2, 1)]
    [InlineData(2, 2)]
    public void TryFactorize_WhenAnEntryIsNaN_ReturnsFalse(int row, int column)
    {
        var a = Matrix<double>.From([[4, 2, 2], [2, 5, 3], [2, 3, 6]]);
        a[row, column] = double.NaN;
        a[column, row] = double.NaN;

        Assert.False(Cholesky<double>.TryFactorize(a, out _));
    }

    [Fact]
    public void TryFactorize_WhenOnlyAnEntryAboveTheDiagonalIsNaN_ReturnsFalse() =>
        Assert.False(Cholesky<double>.TryFactorize(Matrix<double>.From([[4, double.NaN], [2, 5]]), out _));

    [Fact]
    public void TryFactorize_WhenMatrixIsNotSquare_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => Cholesky<double>.TryFactorize(new Matrix<double>(2, 3), out _));
    }

    [Fact]
    public void Solve_WhenGivenWrongNumberOfValues_ThrowsArgumentException()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 3]]));

        var tooMany = Assert.Throws<ArgumentException>("b", () => c.SolveLower(new Vector<double>(3)));
        var tooFew = Assert.Throws<ArgumentException>("b", () => c.Solve([1]));

        Assert.Contains("Expected 2 values, but got 3", tooMany.Message);
        Assert.Contains("Expected 2 values, but got 1", tooFew.Message);
    }

    [Fact]
    public void Solve_WhenMatrixHasWrongNumberOfRows_ThrowsArgumentException()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 3]]));

        var lowerError = Assert.Throws<ArgumentException>("b", () => c.SolveLower(new Matrix<double>(3, 2)));
        var error = Assert.Throws<ArgumentException>("b", () => c.Solve(new Matrix<double>(3, 2)));

        Assert.Contains("Expected 2 rows, but got 3", lowerError.Message);
        Assert.Contains("Expected 2 rows, but got 3", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Solve_WhenAValueIsNotFinite_NamesItsPosition(double value)
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 3]]));
        var b = Vector<double>.From([8, value]);

        var lowerError = Assert.Throws<ArgumentException>("b", () => c.SolveLower(b));
        var error = Assert.Throws<ArgumentException>("b", () => c.Solve(b));

        Assert.Contains($"b[1] is {value}", lowerError.Message);
        Assert.Contains($"b[1] is {value}", error.Message);
    }

    [Fact]
    public void Solve_WhenAnEntryOfTheMatrixIsNotFinite_NamesItsPosition()
    {
        var c = Cholesky<double>.Factorize(Matrix<double>.From([[4, 2], [2, 3]]));
        var b = Matrix<double>.From([[1, 2], [double.NaN, 3]]);

        var lowerError = Assert.Throws<ArgumentException>("b", () => c.SolveLower(b));
        var error = Assert.Throws<ArgumentException>("b", () => c.Solve(b));

        Assert.Contains("(1, 0) is NaN", lowerError.Message);
        Assert.Contains("(1, 0) is NaN", error.Message);
    }

    /// <summary>Symmetric, with a diagonal large enough to make it positive definite.</summary>
    private static Matrix<double> PositiveDefinite(int size) =>
        Matrix<double>.Create(size, size, (i, j) => i == j ? 10 + i : 1.0 / (1 + i + j));

    [Fact]
    public void TryFactorize_WhenManyValuesAreAlmostTheSame_AcceptsALittleNoise()
    {
        // the condition number is about 300 * 2e10 = 6e12, and the limit is 4.5e14
        var covariance = Matrix<double>.CreateSymmetric(300, (i, j) => i == j ? 1 + 1e-10 : 1);

        Assert.True(Cholesky<double>.TryFactorize(covariance, out _));
    }

    /// <summary>L from its formula, one entry at a time.</summary>
    private static Matrix<double> PlainLower(Matrix<double> a)
    {
        var lower = new Matrix<double>(a.Rows, a.Rows);
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var s = a[i, j] - Enumerable.Range(0, j).Sum(k => lower[i, k] * lower[j, k]);
                lower[i, j] = i == j ? Math.Sqrt(s) : s / lower[j, j];
            }
        }

        return lower;
    }
}
