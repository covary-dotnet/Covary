using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class QrTests
{
    [Fact]
    public void SolveClosest_WhenFittingALine_ReturnsInterceptAndSlope()
    {
        // the points (0, 1), (1, 2) and (2, 6) are not on one line. The averages are x = 1 and y = 3
        // slope     = sum((x - 1) * (y - 3)) / sum((x - 1)^2) = (2 + 0 + 3) / (1 + 0 + 1) = 2.5
        // intercept = 3 - 2.5 * 1 = 0.5
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));

        AssertClose([0.5, 2.5], qr.SolveClosest(Vector<double>.From([1, 2, 6])), 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenAnExactAnswerExists_ReturnsIt()
    {
        // 2 * 1 + 1 * 2 = 4 and 1 * 1 + 3 * 2 = 7
        var qr = Qr<double>.Factorize(Matrix<double>.From([[2, 1], [1, 3]]));

        AssertClose([1, 2], qr.SolveClosest(Vector<double>.From([4, 7])), 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenUsedTwice_AnswersEachRightHandSide()
    {
        // y = 1 + x, then y = 5 - 2 * x
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));

        AssertClose([1, 1], qr.SolveClosest(Vector<double>.From([1, 2, 3])), 1e-14);
        AssertClose([5, -2], qr.SolveClosest(Vector<double>.From([5, 3, 1])), 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));
        double[] array = [1, 2, 6];

        AssertClose([0.5, 2.5], qr.SolveClosest(array), 1e-14);
        AssertClose([0.5, 2.5], qr.SolveClosest([1, 2, 6]), 1e-14);
        AssertClose([0.5, 2.5], qr.SolveClosest(Vector<double>.From(array)), 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenGivenAMatrix_FitsEachColumn()
    {
        // the lines 0.5 + 2.5 * x and 5 - 2 * x from above, in one call
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));

        var fits = qr.SolveClosest(Matrix<double>.FromColumns([1, 2, 6], [5, 3, 1]));

        AssertClose(Matrix<double>.FromColumns([0.5, 2.5], [5, -2]), fits, 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenPointsAreNoisy_AgreesWithTheLineFormula()
    {
        var x = Enumerable.Range(0, 50).Select(i => 0.3 * i - 4).ToArray();
        var y = x.Select(value => 2 - 0.7 * value + Math.Sin(9 * value)).ToArray();

        var meanX = x.Average();
        var meanY = y.Average();
        var slope = x.Zip(y, (xi, yi) => (xi - meanX) * (yi - meanY)).Sum() / x.Sum(xi => (xi - meanX) * (xi - meanX));

        var fit = Qr<double>.Factorize(LineThrough(x)).SolveClosest(Vector<double>.From(y));

        AssertClose([meanY - slope * meanX, slope], fit, 1e-13);
    }

    [Fact]
    public void SolveClosest_WhenColumnsAreNearlyDependent_AgreesWithExactFractions()
    {
        // y = c0 + c1 * year + c2 * year^2. Over six years the three columns are almost multiples of each other
        // the expected values were worked out separately with exact fractions
        double[] years = [2000, 2001, 2002, 2003, 2004, 2005];
        var a = Matrix<double>.Create(6, 3, (i, j) => Math.Pow(years[i], j));

        var fit = Qr<double>.Factorize(a).SolveClosest(Vector<double>.From([3, 1, 4, 1, 5, 9]));

        double[] expected = [34053843.0 / 14, -340269.0 / 140, 17.0 / 28];
        for (var j = 0; j < 3; j++)
        {
            Assert.Equal(1, fit[j] / expected[j], 1e-8);
        }
    }

    [Fact]
    public void SolveClosest_WhenTheFitIsNotExact_LeavesAResidualOrthogonalToEveryColumn()
    {
        var a = Matrix<double>.Create(30, 5, (i, j) => Math.Sin(i * (j + 1)) + j);
        var b = Vector<double>.Create(30, i => Math.Cos(7 * i));

        var residual = b - a * Qr<double>.Factorize(a).SolveClosest(b);

        Assert.True(residual.Norm > 1);
        AssertClose([0, 0, 0, 0, 0], a.Transpose() * residual, 1e-12);
    }

    [Fact]
    public void SolveClosest_WhenTheNormalEquationsAreSingular_StillFindsTheAnswer()
    {
        // 1 + 1e-16 rounds to 1, so A^T * A becomes [1 1; 1 1], which has no inverse
        // the answer is [1, 1], because the rows give 1 + 1 = 2, 1e-8 * 1 and 1e-8 * 1
        var a = Matrix<double>.From([[1, 1], [1e-8, 0], [0, 1e-8]]);
        var b = Vector<double>.From([2, 1e-8, 1e-8]);

        Assert.False(Cholesky<double>.TryFactorize(a.Transpose() * a, out _));
        AssertClose([1, 1], Qr<double>.Factorize(a).SolveClosest(b), 1e-7);
    }

    [Fact]
    public void SolveClosest_WhenXIsATimestamp_FindsTheSlope()
    {
        // seconds since 1970, one second apart, with y going up by 2 each second
        double[] seconds = [1.7e9, 1.7e9 + 1, 1.7e9 + 2, 1.7e9 + 3];

        var fit = Qr<double>.Factorize(LineThrough(seconds)).SolveClosest(Vector<double>.From([5, 7, 9, 11]));

        Assert.Equal(2, fit[1], 1e-6);
    }

    [Theory]
    [InlineData(1e-200)]
    [InlineData(1e200)] // its square is above the largest double
    [InlineData(double.MaxValue / 2)]
    public void SolveClosest_WhenUnitsOfAColumnChange_ChangesOnlyThatAnswer(double unit)
    {
        // y = 1 + 3 * x, with x in units of its own
        var qr = Qr<double>.Factorize(LineThrough([0, unit, 2 * unit]));

        var fit = qr.SolveClosest(Vector<double>.From([1, 4, 7]));

        AssertClose([1, 3], Vector<double>.From([fit[0], fit[1] * unit]), 1e-14);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(0.2)]
    [InlineData(0.05)]
    public void SolveClosest_WhenColumnsShareMostOfTheirLength_KeepsTheDigits(double ownPart)
    {
        // every column is the same wave plus a small part of its own, so the first direction takes most of each
        var random = new Random(3);
        var a = Matrix<double>.Create(200, 60, (i, _) => Math.Sin(i) + ownPart * (2 * random.NextDouble() - 1));
        var ones = Vector<double>.Create(60, _ => 1);

        var x = Qr<double>.Factorize(a).SolveClosest(a * ones);

        // the condition number is about 20 / ownPart, and epsilon is 2e-16. Allow 20 times their product
        AssertClose(ones, x, 20 * 20 / ownPart * 2e-16);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = LineThrough([3, 4]);

        Qr<double>.Factorize(a);

        AssertRows(a, [1, 3], [1, 4]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(5)]
    [InlineData(0.1)]
    [InlineData(1e200)]
    [InlineData(1e-200)]
    public void Factorize_WhenEveryXIsEqual_SaysWhichColumnIsTheProblem(double x)
    {
        var a = Matrix<double>.Create(1000, 2, (_, j) => j == 0 ? 1 : x);

        var error = Assert.Throws<CalculationException>(() => Qr<double>.Factorize(a));

        Assert.Contains("Column 1", error.Message);
    }

    [Theory]
    [InlineData(0, 1, 2)]
    [InlineData(0, 2, 1)]
    [InlineData(2, 1, 0)]
    public void Factorize_WhenColumnsAreLinearlyDependent_ThrowsInAnyOrder(int first, int second, int third)
    {
        // the timestamp is 1.7e9 times the column of ones, plus the seconds since the first point
        // taking the ones out of the timestamps leaves few correct digits, which can hide this in some orders
        int[] order = [first, second, third];
        var a = Matrix<double>.Create(10, 3, (i, j) => new[] { 1, 1.7e9 + i, i }[order[j]]);

        var error = Assert.Throws<CalculationException>(() => Qr<double>.Factorize(a));

        Assert.Contains("a linear combination of the other columns", error.Message);
    }

    [Theory]
    [InlineData(0, 1, 2, 3)]
    [InlineData(3, 2, 1, 0)]
    [InlineData(1, 3, 0, 2)]
    [InlineData(2, 0, 3, 1)]
    public void Factorize_WhenAnotherColumnHasLittleLeft_DoesNotBlameThatOne(int first, int second, int third, int last)
    {
        // column 2 is made from columns 0 and 1. Column 3 is almost column 1, but keeps a billionth of its own
        int[] places = [first, second, third, last];
        var a = Matrix<double>.Create(10, 4, (i, j) => places[j] switch
        {
            0 => 1,
            1 => Math.Sin(i),
            2 => 0.3 + 0.7 * Math.Sin(i),
            _ => Math.Sin(i) + 1e-9 * Math.Cos(3 * i),
        });

        var error = Assert.Throws<CalculationException>(() => Qr<double>.Factorize(a));

        Assert.DoesNotContain($"Column {Array.IndexOf(places, 3)} ", error.Message);
    }

    [Fact]
    public void SolveClosest_WhenAnUnknownIsZero_FindsIt()
    {
        // x = 0 and 3x + y = 7, and then a third equation y = 7 that agrees with them
        // what rounding leaves in x is harmless, because Qr looks only at A, where the columns are far from dependent
        var two = Qr<double>.Factorize(Matrix<double>.From([[1, 0], [3, 1]]));
        var three = Qr<double>.Factorize(Matrix<double>.From([[1, 0], [3, 1], [0, 1]]));

        AssertClose([0, 7], two.SolveClosest(Vector<double>.From([0, 7])), 1e-14);
        AssertClose([0, 7], three.SolveClosest(Vector<double>.From([0, 7, 7])), 1e-14);
    }

    [Fact]
    public void Factorize_WhenNotOneDigitIsCertain_Throws()
    {
        // a polynomial of degree 17 through x = 1, 2, ..., 18. No column is exactly a combination of the others, but
        // if every coefficient is 1, rounding alone can give values in the millions
        var powers = Matrix<double>.Create(18, 18, (i, j) => Math.Pow(i + 1, j));

        Assert.Throws<CalculationException>(() => Qr<double>.Factorize(powers));
    }

    [Fact]
    public void Factorize_WhenGivenFloats_UsesTheRoundingErrorOfAFloat()
    {
        // 1001 * 999 - 1000 * 1000 = -1, so the columns differ in the 6th digit. x = 1001 and y = -1002 give 1 and 2
        var qr = Qr<double>.Factorize(Matrix<double>.From([[1001, 1000], [1000, 999]]));

        AssertClose([1001, -1002], qr.SolveClosest(Vector<double>.From([1, 2])), 1e-6);
        Assert.Throws<CalculationException>(
            () => Qr<float>.Factorize(Matrix<float>.From([[1001, 1000], [1000, 999]])));
    }

    [Fact]
    public void Factorize_WhenThereAreFewerRowsThanColumns_ThrowsArgumentException()
    {
        var error = Assert.Throws<ArgumentException>("a", () => Qr<double>.Factorize(LineThrough([5])));

        Assert.Contains("1 by 2", error.Message);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var error = Assert.Throws<ArgumentException>("a", () => Qr<double>.Factorize(LineThrough([0, 1, value])));

        Assert.Contains("(2, 1)", error.Message);
    }

    [Fact]
    public void SolveClosest_WhenGivenWrongNumberOfValues_ThrowsArgumentException()
    {
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));

        Assert.Throws<ArgumentException>("b", () => qr.SolveClosest(new Vector<double>(2)));
        Assert.Throws<ArgumentException>("b", () => qr.SolveClosest(new Matrix<double>(2, 3)));
    }

    [Fact]
    public void SolveClosest_WhenAValueIsNotFinite_NamesItsPosition()
    {
        var qr = Qr<double>.Factorize(LineThrough([0, 1, 2]));

        var error = Assert.Throws<ArgumentException>(
            "b", () => qr.SolveClosest(Vector<double>.From([1, double.NaN, 3])));

        Assert.Contains("b[1] is NaN", error.Message);

        var inMatrix = Assert.Throws<ArgumentException>(
            "b", () => qr.SolveClosest(Matrix<double>.FromColumns([1, 2, 3], [1, 2, double.NaN])));
        Assert.Contains("(2, 1) is NaN", inMatrix.Message);
    }

    /// <summary>One row [1, x] for each point, so that A * [intercept, slope] = intercept + slope * x.</summary>
    private static Matrix<double> LineThrough(double[] x) =>
        Matrix<double>.Create(x.Length, 2, (i, j) => j == 0 ? 1 : x[i]);
}
