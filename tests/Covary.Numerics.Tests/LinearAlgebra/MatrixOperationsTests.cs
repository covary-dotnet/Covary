using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class MatrixOperationsTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(1e-200)] // its square is 0 in a double
    [InlineData(1e200)] // and the square of this is infinite
    public void FrobeniusNorm_WhenGivenWorkedExample_IsTheRootOfTheSumOfSquares(double unit)
    {
        // 1 + 4 + 4 + 16 = 25, whose root is 5
        var a = Matrix<double>.From([[1, 2], [-2, 4]]) * unit;

        Assert.Equal(5, a.FrobeniusNorm / unit, 1e-14);
    }

    [Fact]
    public void FrobeniusNorm_WhenMatrixHasSingularValues_IsTheNormOfThose()
    {
        // U and V only rotate and reflect, which keeps the sum of the squares
        var a = Matrix<double>.Create(20, 30, (i, j) => Math.Sin(i * j) + Math.Cos(i + 2 * j));

        Assert.Equal(Svd<double>.Factorize(a).Values.Norm, a.FrobeniusNorm, 1e-12);
    }

    [Fact]
    public void FrobeniusNorm_WhenThereAreManyFloats_CountsEveryOne()
    {
        // a million entries of 1, so the root of a million
        var a = Matrix<float>.Create(1000, 1000, (_, _) => 1);

        Assert.Equal(1000f, a.FrobeniusNorm, 0.01f);
    }

    [Fact]
    public void FrobeniusNorm_WhenThereAreNoEntries_IsZero()
    {
        Assert.Equal(0, new Matrix<double>(3, 0).FrobeniusNorm);
    }

    [Fact]
    public void PseudoInverse_WhenThereIsAnInverse_ReturnsIt()
    {
        // [2 1; 1 1] * [1 -1; -1 2] = [1 0; 0 1]
        var a = Matrix<double>.From([[2, 1], [1, 1]]);

        AssertClose(Matrix<double>.From([[1, -1], [-1, 2]]), a.PseudoInverse(), 1e-14);
    }

    [Fact]
    public void PseudoInverse_WhenManyAnswersFit_FindsTheShortest()
    {
        // x + y = 2 is a line, and [1, 1] is its closest point to the origin
        var x = Matrix<double>.From([[1, 1]]).PseudoInverse() * Vector<double>.From([2]);

        AssertClose([1, 1], x, 1e-15);
    }

    [Fact]
    public void PseudoInverse_WhenNoAnswerFits_FindsTheClosest()
    {
        // x = 1 and x = 3 cannot both hold, and x = 2 misses each by 1
        var x = Matrix<double>.From([[1], [1]]).PseudoInverse() * Vector<double>.From([1, 3]);

        AssertClose([2], x, 1e-15);
    }

    [Fact]
    public void PseudoInverse_WhenMatrixIsTall_AgreesWithExactFractions()
    {
        // (A^T * A)^-1 * A^T, worked out separately in exact fractions, using SymPy
        var a = Matrix<double>.From([[1, 2, 0], [3, -1, 2], [0, 4, 1], [2, 2, -3]]);

        var expected = Matrix<double>.From([[50, 204, -36, 124], [70, -42, 168, 28], [20, 118, 113, -187]]) / 910;
        AssertClose(expected, a.PseudoInverse(), 1e-15);
    }

    [Fact]
    public void PseudoInverse_WhenMatrixIsSingular_LeavesOutTheDirectionThatIsLost()
    {
        // this can be checked by hand: A * P * A = A, P * A * P = P, and A * P and P * A are symmetric
        var a = Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);

        var expected = Matrix<double>.From([[-23, -6, 11], [-2, 0, 2], [19, 6, -7]]) / 36;
        AssertClose(expected, a.PseudoInverse(), 1e-14);
    }

    [Theory]
    [InlineData(1e-12, 1e12)]
    [InlineData(1e-20, 0)] // the rank is 1, so this counts as 0, and not as something to divide by
    public void PseudoInverse_WhenAValueIsSmall_FollowsTheRank(double small, double expected)
    {
        var a = Matrix<double>.From([[1, 0], [0, small]]);

        Assert.Equal(expected == 0 ? 1 : 2, Svd<double>.Factorize(a).Rank);
        Assert.Equal(expected, a.PseudoInverse()[1, 1], 1e-3);
    }

    [Theory]
    [InlineData(7, 7, 7)]
    [InlineData(9, 5, 5)]
    [InlineData(5, 9, 5)]
    [InlineData(8, 8, 3)]
    [InlineData(9, 6, 2)]
    [InlineData(6, 9, 2)]
    [InlineData(4, 3, 0)]
    public void PseudoInverse_WhenGivenAnyShapeAndRank_SatisfiesThePenroseEquations(int rows, int columns, int rank)
    {
        // a product through few rows cannot have a higher rank. Whole numbers keep it exact
        var random = new Random(1);
        var left = Matrix<double>.Create(rows, rank, (_, _) => random.Next(-3, 4));
        var a = left * Matrix<double>.Create(rank, columns, (_, _) => random.Next(-3, 4));
        Assert.Equal(rank, Svd<double>.Factorize(a).Rank);

        foreach (var unit in new[] { 1, 1e-150, 1e150 })
        {
            var scaled = a * unit;

            var p = scaled.PseudoInverse();

            // only one matrix satisfies all four. In another unit it is the same matrix divided by that unit
            var ap = scaled * p;
            var pa = p * scaled;
            AssertClose(a, ap * a, 1e-12);
            AssertClose(p * unit, pa * (p * unit), 1e-12);
            AssertClose(ap.Transpose(), ap, 1e-13);
            AssertClose(pa.Transpose(), pa, 1e-13);
        }
    }

    [Fact]
    public void PseudoInverse_WhenMatrixHasNoRows_KeepsTheShape()
    {
        var p = new Matrix<double>(0, 3).PseudoInverse();

        Assert.Equal((3, 0), (p.Rows, p.Columns));
    }

    [Fact]
    public void PseudoInverse_WhenAnEntryIsNotFinite_NamesItsPosition()
    {
        var error = Assert.Throws<ArgumentException>(() => Matrix<double>.From([[1, double.NaN]]).PseudoInverse());

        Assert.Contains("(0, 1)", error.Message);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(-20)]
    [InlineData(1000)]
    public void Exponential_OfASpeedAtARightAngle_IsARotation(double t)
    {
        // A = [0, -1; 1, 0] has A^2 = -I, A^3 = -A and A^4 = I. So the even powers in the series add up to
        // 1 - t^2 / 2! + t^4 / 4! - ..., which is cos(t), times I, and the odd ones to sin(t), times A
        var rotation = (Matrix<double>.From([[0, -1], [1, 0]]) * t).Exponential();

        var (sin, cos) = Math.SinCos(t);
        AssertClose(Matrix<double>.From([[cos, -sin], [sin, cos]]), rotation, 1e-12);
    }

    [Fact]
    public void Exponential_WhenAPowerIsZero_IsTheSumOfTheFewTermsBefore()
    {
        // position, speed and acceleration after 2 seconds: x + 2v + 2^2 / 2 * a, v + 2a, and a
        var rates = Matrix<double>.From([[0, 1, 0], [0, 0, 1], [0, 0, 0]]);

        AssertClose(Matrix<double>.From([[1, 2, 2], [0, 1, 2], [0, 0, 1]]), (rates * 2).Exponential(), 1e-15);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(10_000)] // from about here on, a matrix whose powers do not end is refused
    [InlineData(1e9f)]
    public void Exponential_WhenAPowerIsZero_HasNoLimitOnTheTime(float t)
    {
        // position, speed, acceleration and how fast that changes. The order of the rows does not matter
        var inOrder = Matrix<float>.From([[0, t, 0, 0], [0, 0, t, 0], [0, 0, 0, t], [0, 0, 0, 0]]);
        var shuffled = Matrix<float>.From([[0, 0, 0, t], [t, 0, 0, 0], [0, 0, 0, 0], [0, 0, t, 0]]);

        var x = inOrder.Exponential();
        var y = shuffled.Exponential();

        double[] expected = [1, t, (double)t * t / 2, (double)t * t * t / 6];
        int[] places = [1, 0, 3, 2]; // where each row of the first is in the second
        for (var i = 0; i < 4; i++)
        {
            for (var j = 0; j < 4; j++)
            {
                var value = j < i ? 0 : expected[j - i];
                Assert.Equal(value, x[i, j], 1e-6 * value);
                Assert.Equal(value, y[places[i], places[j]], 1e-6 * value);
            }
        }
    }

    [Fact]
    public void Exponential_WhenThe16thPowerIsZero_HasNoLimitButThe17thMayHave()
    {
        // each row changes at the rate of the next, so A^n = 0 for n rows, and the first row is t^k / k!
        static Matrix<double> Chain(int rows) => Matrix<double>.Create(rows, rows, (i, j) => j == i + 1 ? 1e13 : 0);

        var x = Chain(16).Exponential();

        var expected = 1.0;
        for (var k = 0; k < 16; k++)
        {
            Assert.Equal(1, x[0, k] / expected, 1e-13);
            expected *= 1e13 / (k + 1);
        }

        Assert.Throws<CalculationException>(() => Chain(17).Exponential());
    }

    [Fact]
    public void Exponential_WhenRoundingAloneMakesAPowerZero_Throws()
    {
        // [x, y; -x^2 / y, -x] has the square 0, but -x^2 / y is rounded, so the square is -0.52 * I. In a float it
        // still comes out as 0. The series up to A^2 then gives 4.85e11 in (1, 0), and mpmath 4.64e11
        const float X = 4400;
        const float Y = 9700;
        var a = new Matrix<float>(9, 9);
        (a[1, 1], a[1, 8], a[8, 0], a[8, 1], a[8, 8]) = (X, Y, 1e8f, -X * X / Y, -X);

        Assert.Throws<CalculationException>(() => a.Exponential());
    }

    [Fact]
    public void Exponential_WhenOnlyTheUnitsMakeItLarge_ThrowsAboveItsLimit()
    {
        // A^2 = I, so e^A = cosh(1) * I + sinh(1) * A. The size is the cube root of 1e36 or 1e40, and the limit is
        // 4.5e12. So close below it only 3 digits are promised
        static Matrix<double> InUnits(double unit) => Matrix<double>.From([[0, unit], [1 / unit, 0]]);

        var x = InUnits(1e36).Exponential();

        Assert.Equal(1, x[0, 0] / Math.Cosh(1), 1e-3);
        Assert.Equal(1, x[0, 1] / (Math.Sinh(1) * 1e36), 1e-3);
        Assert.Throws<CalculationException>(() => InUnits(1e40).Exponential());
    }

    [Fact]
    public void Exponential_OfACarWithDrag_IsTheTransitionOfItsPositionAndSpeed()
    {
        // speed' = -speed / 5 gives speed * e^(-t / 5), and its integral is the distance, 5 * speed * (1 - e^(-t / 5))
        var transition = (Matrix<double>.From([[0, 1], [0, -0.2]]) * 3).Exponential();

        var kept = Math.Exp(-3 / 5.0);
        AssertClose(Matrix<double>.From([[1, 5 * (1 - kept)], [0, kept]]), transition, 1e-15);
    }

    [Fact]
    public void Exponential_WithoutEnoughEigenvectors_IsRight()
    {
        // 3 * I + N, where N^2 = 0. The two commute, so this is e^3 * (I + N)
        var e3 = Math.Exp(3);

        AssertClose(
            Matrix<double>.From([[e3, e3], [0, e3]]),
            Matrix<double>.From([[3, 1], [0, 3]]).Exponential(), 1e-13);
    }

    [Fact]
    public void Exponential_WhenOneEntryIsFarLargerThanItsPowers_KeepsTheSmallOnes()
    {
        // on the diagonal are e and 1 / e, and above it 1e6 * (e - 1 / e) / 2
        // halving until 1e6 is small, and not its powers, would leave an error of 1e-10 in e
        var x = Matrix<double>.From([[1, 1e6], [0, -1]]).Exponential();

        AssertClose([Math.E, Math.Sinh(1)], [x[0, 0], x[0, 1] / 1e6], 1e-12);
        AssertClose([0, 1 / Math.E], x.Row(1), 1e-12);
    }

    [Fact]
    public void Exponential_WhenTheTermsAreFarLargerThanTheAnswer_KeepsItsDigits()
    {
        // the example of Moler and Van Loan. A = V * diag(-1, -17) * V^-1, with [1, 2] and [3, 4] as the columns of V
        // the series alone has terms of 9e6 that cancel, which leaves an error of 4e-9
        var x = Matrix<double>.From([[-49, 24], [-64, 31]]).Exponential();

        var (slow, fast) = (Math.Exp(-1), Math.Exp(-17));
        var expected = Matrix<double>.From(
            [[-2 * slow + 3 * fast, 1.5 * (slow - fast)], [-4 * (slow - fast), 3 * slow - 2 * fast]]);
        AssertClose(expected, x, 1e-12);
    }

    [Fact]
    public void Exponential_OfAFullMatrix_AgreesWithManyDigits()
    {
        var x = Matrix<double>.From([[1, 2, 0, -1], [3, -4, 2, 0], [0, 1, -2, 5], [2, 0, 1, 1]]).Exponential();

        // from mpmath, with 60 digits
        var expected = Matrix<double>.From([
            [3.5283049206719855, 1.4237140934174862, 0.2957555301287724, -2.1335834599624108],
            [5.0578947579807918, 1.7452343527970853, 1.1040470906347844, 1.0525549802669263],
            [11.022686023406555, 3.4743471631719547, 2.9319256383721742, 6.062932988207497],
            [10.111814155633947, 3.2566738012088581, 2.3815160447833244, 4.1546372305619761]]);
        AssertClose(expected, x, 1e-13);
    }

    [Fact]
    public void Exponential_TimesThatOfTheOpposite_IsTheIdentity()
    {
        var random = new Random(1);
        var a = Matrix<double>.Create(40, 40, (_, _) => random.NextDouble() - 0.5);

        AssertClose(Matrix<double>.Identity(40), a.Exponential() * (-a).Exponential(), 1e-12);
    }

    [Theory]
    [InlineData(-10_000, 0)] // e^-10000 is far below the smallest double
    [InlineData(-30, 9.35762296884019e-14)]
    [InlineData(1e-200, 1)]
    [InlineData(0, 1)]
    [InlineData(700, 1.0142320547349667e304)]
    public void Exponential_OfOneNumber_IsThatOfTheNumber(double value, double expected)
    {
        var x = Matrix<double>.From([[value]]).Exponential();

        Assert.Equal(expected, x[0, 0], 1e-12 * expected);
    }

    [Fact]
    public void Exponential_WhenThereAreNoEntries_IsEmpty()
    {
        Assert.Equal(0, new Matrix<double>(0, 0).Exponential().Rows);
    }

    [Fact]
    public void Exponential_InFloat_IsRightToItsDigits()
    {
        var x = Matrix<float>.From([[0, 1], [0, -0.2f]]).Exponential();

        Assert.Equal(5 * (1 - Math.Exp(-0.2)), x[0, 1], 3e-7);
        Assert.Equal(Math.Exp(-0.2), x[1, 1], 3e-7);
    }

    [Fact]
    public void Exponential_OfComplexNumbers_TurnsAroundTheCircle()
    {
        // e^(i * pi) = -1, and with [0, i; i, 0], cos(pi / 2) = 0 and i * sin(pi / 2) = i
        var i = Complex.ImaginaryOne;
        var half = Matrix<Complex>.From([[i * Math.PI]]).Exponential()[0, 0];
        var swap = (Matrix<Complex>.From([[0, i], [i, 0]]) * (Math.PI / 2)).Exponential();

        Assert.True((half + 1).Magnitude < 1e-14);
        Assert.True(swap[0, 0].Magnitude < 1e-14);
        Assert.True((swap[0, 1] - i).Magnitude < 1e-14);
    }

    [Fact]
    public void Exponential_WhenRoundingLeavesNothing_Throws()
    {
        // doubles near 1e17 are 16 apart, so nobody knows where a rotation by 1e17 radians ends. Its cube is infinite
        // at 1e200, and e^710 is above the largest double
        var a = Matrix<double>.From([[0, -1], [1, 0]]);

        Assert.Contains("Rounding", Assert.Throws<CalculationException>(() => (a * 1e17).Exponential()).Message);
        Assert.Contains("Rounding", Assert.Throws<CalculationException>(() => (a * 1e200).Exponential()).Message);
        Assert.Contains(
            "a step on the way",
            Assert.Throws<CalculationException>(() => Matrix<double>.From([[710]]).Exponential()).Message);
    }

    [Fact]
    public void Exponential_WhenEigenvectorsAreNearlyParallel_IsRightOrThrows()
    {
        // the eigenvalues are -1 and -2 for every a, so e^A = p * I + q * A, with p - q = 1 / e and p - 2q = 1 / e^2
        // the entries of A^2 are about a, from products of about a^2 that cancel, so a large a leaves only rounding
        // answers can agree by chance. With one try less, or without the nudge or the extra halvings, some of these
        // were off by a tenth or more
        // it has to answer up to 50,000 and to refuse from 3,000,000. Between them rounding decides, so which of those
        // are refused can differ from one computer to the next
        var q = Math.Exp(-1) - Math.Exp(-2);
        foreach (var a in Enumerable.Range(0, 10_000).Select(i => 3_000 + 601 * i).Append(619_157))
        {
            var matrix = Matrix<double>.From([[a, a + 1], [-(a + 2), -(a + 3)]]);
            try
            {
                var expected = (Math.Exp(-1) + q) * Matrix<double>.Identity(2) + q * matrix;
                AssertClose(expected / a, matrix.Exponential() / a, 0.02);
                Assert.True(a < 3_000_000, $"Answered at {a}");
            }
            catch (CalculationException)
            {
                Assert.True(a > 50_000, $"Refused at {a}");
            }
        }
    }

    [Fact]
    public void Exponential_OfAChainThatSettles_IsAHalfOrThrows()
    {
        // between two states that change at the same rate, half ends up in each. After t = 1e20 every digit is lost
        var rates = Matrix<double>.From([[-1, 1], [1, -1]]);

        AssertClose(Matrix<double>.From([[0.5, 0.5], [0.5, 0.5]]), (rates * 1e6).Exponential(), 1e-9);
        Assert.Throws<CalculationException>(() => (rates * 1e20).Exponential());
        Assert.Throws<CalculationException>(
            () => (Matrix<float>.From([[-1, 1], [1, -1]]) * 1e12f).Exponential());
    }

    [Fact]
    public void Exponential_WhenTheMatrixIsNotUsable_Throws()
    {
        Assert.Throws<ArgumentException>(() => new Matrix<double>(2, 3).Exponential());
        Assert.Throws<ArgumentException>(() => Matrix<double>.From([[1, double.NaN], [0, 1]]).Exponential());
        Assert.Throws<ArgumentException>(() => Matrix<int>.From([[1, 2], [3, 4]]).Exponential());
    }
}
