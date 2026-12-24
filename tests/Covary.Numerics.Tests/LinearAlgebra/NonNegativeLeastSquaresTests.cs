using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class NonNegativeLeastSquaresTests
{
    [Fact]
    public void SolveClosest_WhenLeastSquaresGoesBelowZero_HoldsThatOneAtZero()
    {
        var a = Matrix<double>.From([[1, 0], [0, 1], [1, 1]]);

        // without a limit the closest is [7/3, -5/3]
        AssertClose([7 / 3.0, -5 / 3.0], Qr<double>.Factorize(a).SolveClosest([2, -2, 1]), 1e-14);

        var x = NonNegativeLeastSquares.SolveClosest(a, [2, -2, 1]);

        // with the second at 0, the first is (1 * 2 + 1 * 1) / (1^2 + 1^2) = 1.5, and not 7/3 as before
        Assert.Equal(1.5, x[0], 1e-15);
        Assert.Equal(0, x[1]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2000)] // years
    [InlineData(1.7e9)] // seconds since 1970
    public void SolveClosest_ForALineFarFromZero_FindsItsIntercept(double start)
    {
        // y = 5 + x, in whole numbers, so nothing is rounded before. The 5 is a tiny part of y
        var a = Matrix<double>.Create(20, 2, (i, j) => j == 0 ? 1 : start + i);
        double[] y = [.. Enumerable.Range(0, 20).Select(i => start + i + 5)];

        AssertClose([5, 1], NonNegativeLeastSquares.SolveClosest(a, y), 1e-6);
    }

    [Fact]
    public void SolveClosest_OfAMixture_FindsHowMuchOfEachDye()
    {
        // how much light each of three dyes takes at four colours, and a mixture of 2, 0 and 1 of them
        var dyes = Matrix<double>.FromColumns([9, 5, 1, 0], [6, 7, 3, 1], [0, 2, 6, 8]);

        var amounts = NonNegativeLeastSquares.SolveClosest(dyes, [18, 12, 8, 8]);

        AssertClose([2, 0, 1], amounts, 1e-13);
    }

    [Fact]
    public void SolveClosest_ForSmallWholeNumbers_MatchesExactFractions()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 300; trial++)
        {
            var a = Matrix<double>.Create(4, 3, (_, _) => random.Next(-2, 10));
            var b = Vector<double>.Create(4, _ => random.Next(-9, 10));
            if (ExactAnswer(a, b) is not { } expected) continue; // the columns are dependent

            AssertClose(expected, NonNegativeLeastSquares.SolveClosest(a, b), 1e-12);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1000)]
    public void SolveClosest_WhenColumnsNearlyMakeUpEachOther_MatchesExactFractions(int error)
    {
        // 1, t, t^2, ... from t = 500 look alike: once each has a length of 1, the condition number is 5e10
        // all numbers are whole and below 2^53, so nothing is rounded before the method starts
        var powers = Matrix<double>.Create(30, 6, (i, k) => Math.Pow(500 + i, k));
        var random = new Random(1);
        for (var trial = 0; trial < 10; trial++)
        {
            var amounts = Vector<double>.Create(6, _ => Math.Max(0, random.Next(-9, 10)));
            var b = powers * amounts + Vector<double>.Create(30, _ => random.Next(-error, error + 1));

            var x = NonNegativeLeastSquares.SolveClosest(powers, b);

            // compare what each power adds in the middle, at t = 515, with the largest of them
            // rounding can move x by up to 1e-16 times the condition number, which is 5e-6
            var expected = ExactAnswer(powers, b)!;
            double[] parts = [.. expected.Select((value, k) => value * Math.Pow(515, k))];
            for (var k = 0; k < 6; k++)
            {
                Assert.Equal(parts[k], x[k] * Math.Pow(515, k), 1e-5 * parts.Max());
            }
        }
    }

    [Fact]
    public void SolveClosest_WhenDyesShareAlmostAllTheirLight_FindsHowMuchOfEach()
    {
        // each of 8 dyes is a mixture of 8 hidden ones, and each hidden one is 20 times fainter than the one before
        // so the last is 1e9 times fainter than the first, and only it tells some of the dyes apart
        var random = new Random(1);
        for (var trial = 0; trial < 100; trial++)
        {
            var hidden = Matrix<double>.Create(30, 8, (_, k) => random.NextDouble() * Math.Pow(20, -k));
            var dyes = hidden * Matrix<double>.Create(8, 8, (_, _) => random.NextDouble());
            var amounts = Vector<double>.Create(8, _ => Math.Max(0, random.Next(-9, 10)));

            // rounding dyes * amounts moves the amounts too, by up to 1e-5
            AssertClose(amounts, NonNegativeLeastSquares.SolveClosest(dyes, dyes * amounts), 1e-4);
        }
    }

    [Fact]
    public void SolveClosest_ForAnyReadings_LeavesNothingThatMoreOfAColumnWouldExplain()
    {
        var random = new Random(1);
        var a = Matrix<double>.Create(200, 40, (_, _) => random.NextDouble());
        var b = Vector<double>.Create(200, _ => 5 * random.NextDouble());

        var x = NonNegativeLeastSquares.SolveClosest(a, b);

        // the conditions of Karush, Kuhn and Tucker: column_j . residual is 0 if x_j is above 0, and else at most 0
        var residual = b - a * x;
        Assert.Contains(x.ToArray(), value => value == 0);
        for (var j = 0; j < 40; j++)
        {
            var product = a.Column(j).Dot(residual);
            if (x[j] > 0) Assert.Equal(0, product, 1e-11);
            else Assert.True(x[j] == 0 && product < 0);
        }
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e300)]
    public void SolveClosest_InOtherUnits_GivesTheSameAnswer(double size)
    {
        var a = Matrix<double>.From([[3, 1, 2], [1, 4, 1], [2, 2, 5], [1, 0, 3]]);
        double[] b = [7, -2, 9, 4];
        double[] units = [1e-9 * size, 1 * size, 1e5 * size];

        var x = NonNegativeLeastSquares.SolveClosest(a, b);
        var other = NonNegativeLeastSquares.SolveClosest(
            Matrix<double>.Create(4, 3, (i, j) => a[i, j] * units[j]), [.. b.Select(value => size * value)]);

        AssertClose(x, Vector<double>.Create(3, j => other[j] * (units[j] / size)), 1e-13);
    }

    [Fact]
    public void SolveClosest_WhenNothingHelps_IsExactlyZero()
    {
        var a = Matrix<double>.From([[1, 2], [3, 1]]);

        Assert.Equal([0, 0], NonNegativeLeastSquares.SolveClosest(a, [-1, -2]).ToArray());
        Assert.Equal([0, 0], NonNegativeLeastSquares.SolveClosest(a, [0, 0]).ToArray());
    }

    [Fact]
    public void SolveClosest_WithMoreColumnsThanRows_HasAnAnswerIfOnlyOneIsClosest()
    {
        // all three point up or to the right, so the closest to [2, -1] is along the first, and only there
        var a = Matrix<double>.From([[1, 1, 0], [0, 1, 1]]);

        AssertClose([2, 0, 0], NonNegativeLeastSquares.SolveClosest(a, [2, -1]), 1e-15);
    }

    [Fact]
    public void SolveClosest_WhenManyAnswersAreEquallyClose_Throws()
    {
        // two dyes that look the same: 1 and 3 of them, or 4 and 0
        var same = Matrix<double>.From([[1, 1, 0], [2, 2, 1], [3, 3, 5]]);
        var error = Assert.Throws<CalculationException>(() => NonNegativeLeastSquares.SolveClosest(same, [4, 9, 17]));
        Assert.Contains("equally close", error.Message);

        // no two are the same, but the first is 3/2 of the second and 1/2 of the third
        var three = Matrix<double>.From([[-2, -1, -1], [2, 2, -2], [0, 0, 0]]);
        Assert.Throws<CalculationException>(() => NonNegativeLeastSquares.SolveClosest(three, [-1, 1, -9]));

        // any amount of nothing
        var nothing = Matrix<double>.From([[1, 0], [2, 0], [3, 0]]);
        Assert.Throws<CalculationException>(() => NonNegativeLeastSquares.SolveClosest(nothing, [1, 2, 4]));
    }

    [Fact]
    public void SolveClosest_WhenManyAnswersAreEquallyClose_NamesColumnsThatTheFitDoesNotNeed()
    {
        // [0, 0.5, 4.5] fits exactly, and so does [3, 2, 0]. None does without the second column
        var a = Matrix<double>.From([[1, 1, 1], [0, -3, -1]]);
        var error = Assert.Throws<CalculationException>(() => NonNegativeLeastSquares.SolveClosest(a, [5, -6]));
        Assert.EndsWith("leave out each of these columns: 0", error.Message);

        var without = Matrix<double>.From([[1, 1], [-3, -1]]);
        AssertClose([0.5, 4.5], NonNegativeLeastSquares.SolveClosest(without, [5, -6]), 1e-14);
    }

    [Fact]
    public void SolveClosest_WhenHoldingAllBelowZeroAtOnceWouldGoRoundForEver_StillEnds()
    {
        // holding only the first that reaches 0 makes each round closer than the last. All at once does not
        var a = Matrix<double>.From([[-2, 9, 3, 5], [2, 4, -5, -2], [8, -7, -9, -9], [-8, 6, 1, 4]]);
        var b = Vector<double>.From([2, 1, 3, -6]);

        AssertClose(ExactAnswer(a, b)!, NonNegativeLeastSquares.SolveClosest(a, b), 1e-13);
    }

    [Fact]
    public void SolveClosest_InFloat_IsRightToItsDigits()
    {
        var a = Matrix<float>.From([[9, 6, 0], [5, 7, 2], [1, 3, 6], [0, 1, 8]]);

        var amounts = NonNegativeLeastSquares.SolveClosest(a, [18, 12, 8, 8]);

        Assert.Equal(2, amounts[0], 2e-6f);
        Assert.Equal(0, amounts[1], 2e-6f);
        Assert.Equal(1, amounts[2], 2e-6f);
    }

    [Fact]
    public void SolveClosest_WhenAnArgumentIsNotUsable_NamesIt()
    {
        var a = Matrix<double>.From([[1, 2], [3, 4]]);

        Assert.Throws<ArgumentException>(
            "a", () => NonNegativeLeastSquares.SolveClosest(new Matrix<double>(2, 0), [1, 2]));
        Assert.Throws<ArgumentException>("a", () => NonNegativeLeastSquares.SolveClosest(new Matrix<double>(0, 2), []));
        Assert.Throws<ArgumentException>("b", () => NonNegativeLeastSquares.SolveClosest(a, [1, 2, 3]));
        Assert.Throws<ArgumentException>("b", () => NonNegativeLeastSquares.SolveClosest(a, [1, double.NaN]));

        a[1, 0] = double.PositiveInfinity;
        Assert.Throws<ArgumentException>("a", () => NonNegativeLeastSquares.SolveClosest(a, [1, 2]));
    }

    /// <summary>
    /// Tries every set of columns that may be above 0, in exact fractions, and gives the one that meets the conditions
    /// for the lowest point. Null if some columns are dependent.
    /// </summary>
    private static double[]? ExactAnswer(Matrix<double> a, Vector<double> b)
    {
        int[] all = [.. Enumerable.Range(0, a.Columns)];
        var equations = new NormalEquations(a, b);
        if (equations.Solve() is null) return null;

        for (var set = 0; ; set++)
        {
            int[] free = [.. all.Where(j => (set >> j & 1) == 1)];
            var x = equations.Solve(free)!;
            Fraction Slope(int i) =>
                all.Aggregate(equations.Target[i], (rest, j) => rest - equations.Square[i][j] * x[j]);
            if (all.All(j => free.Contains(j) ? x[j] > 0 : Slope(j) <= 0))
                return [.. x.Select(value => value.ToDouble())];
        }
    }
}
