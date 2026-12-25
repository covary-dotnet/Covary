using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Algebra;

public class PolynomialTests
{
    // 6 - 5x + x^2 = (x - 2) * (x - 3)
    private static readonly Polynomial Quadratic = new(6, -5, 1);

    [Fact]
    public void Constructor_WhenThereAreZerosAtTheEnd_DropsThem()
    {
        var line = new Polynomial(3, 2, 0, 0);

        Assert.Equal(1, line.Degree);
        Assert.Equal([3, 2], line.Coefficients);

        Assert.Equal(0, new Polynomial(0, 0).Degree);
    }

    [Fact]
    public void Constructor_WhenTheArrayChangesLater_KeepsItsOwnValues()
    {
        double[] values = [6, -5, 1];
        var polynomial = new Polynomial(values);
        values[0] = 100;

        Assert.Equal([6, -5, 1], polynomial.Coefficients);
    }

    [Fact]
    public void Constructor_WhenCoefficientsAreMissingOrNotFinite_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("coefficients", () => new Polynomial());

        var error = Assert.Throws<ArgumentException>("coefficients", () => new Polynomial(1, double.NaN));
        Assert.Contains("coefficients[1] is NaN", error.Message);
    }

    [Fact]
    public void At_WhenPolynomialIsAQuadratic_MatchesHandWorking()
    {
        // 6 - 5 * 4 + 4^2 = 2
        Assert.Equal(2, Quadratic.At(4));
        Assert.Equal(6, Quadratic.At(0));
    }

    [Fact]
    public void Arithmetic_WhenPolynomialsAreSmall_MatchesHandWorking()
    {
        var a = new Polynomial(-2, 1);
        var b = new Polynomial(-3, 1);

        // (x - 2) * (x - 3) = x^2 - 3x - 2x + 6
        Assert.Equal([6, -5, 1], (a * b).Coefficients);

        // 6 - 5x + x^2 + x - 2 = 4 - 4x + x^2, in either order
        Assert.Equal([4, -4, 1], (Quadratic + a).Coefficients);
        Assert.Equal([4, -4, 1], (a + Quadratic).Coefficients);

        // x - 2 - (6 - 5x + x^2) = -8 + 6x - x^2
        Assert.Equal([-8, 6, -1], (a - Quadratic).Coefficients);
        Assert.Equal([12, -10, 2], (2 * Quadratic).Coefficients);
        Assert.Equal([-6, 5, -1], (-Quadratic).Coefficients);

        // the x^2 cancels, which leaves a line
        Assert.Equal(1, (Quadratic - new Polynomial(0, 0, 1)).Degree);
    }

    [Fact]
    public void Derivative_WhenPolynomialIsSmall_MatchesHandWorking()
    {
        // 6 has slope 0, -5x has slope -5 and x^2 has slope 2x
        Assert.Equal([-5, 2], Quadratic.Derivative().Coefficients);
        Assert.Equal([0], new Polynomial(7).Derivative().Coefficients);
    }

    [Fact]
    public void Derivative_WhenPolynomialHasManyTerms_AgreesWithTheEstimate()
    {
        var polynomial = new Polynomial(2, -1, 0.5, 3, 0, -0.7);

        foreach (var x in new[] { -1.5, 0, 0.3, 2 })
        {
            Assert.Equal(Derivative.At(polynomial.At, x, largestStep: 1), polynomial.Derivative().At(x), 1e-8);
        }
    }

    [Fact]
    public void Integral_WhenPolynomialIsAQuadratic_MatchesHandWorking()
    {
        // 6x - 5x^2 / 2 + x^3 / 3 at 2 is 12 - 10 + 8/3 = 14/3, and at 0 it is 0
        Assert.Equal(14.0 / 3, Quadratic.Integral(0, 2), 1e-15);
        Assert.Equal(-14.0 / 3, Quadratic.Integral(2, 0), 1e-15);

        // the curve is below the axis between its roots: (18 - 45/2 + 9) - 14/3 = -1/6
        Assert.Equal(-1.0 / 6, Quadratic.Integral(2, 3), 1e-14);
    }

    [Fact]
    public void Integral_WhenPolynomialHasManyTerms_AgreesWithTheEstimate()
    {
        var polynomial = new Polynomial(2, -1, 0.5, 3, 0, -0.7);

        Assert.Equal(Integral.Between(polynomial.At, -1, 2), polynomial.Integral(-1, 2), 1e-9);
    }

    [Fact]
    public void Integral_WhenAnEndIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("from", () => Quadratic.Integral(double.NegativeInfinity, 0));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => Quadratic.Integral(0, double.NaN));
    }

    [Theory]
    [InlineData(new double[] { 6, -5, 1 }, "6 - 5x + x^2")]
    [InlineData(new double[] { 0, -1, 0, 2.5 }, "-x + 2.5x^3")]
    [InlineData(new double[] { -1, 1 }, "-1 + x")]
    [InlineData(new double[] { 0 }, "0")]
    public void ToString_WhenTermsAreMissingOrNegative_ReadsLikeMaths(double[] coefficients, string expected)
    {
        Assert.Equal(expected, new Polynomial(coefficients).ToString());
    }

    // ----- roots ------

    [Fact]
    public void RealRoots_WhenRootsAreWholeNumbers_FindsThemSmallestFirst()
    {
        Assert.Equal([2.5], new Polynomial(-5, 2).RealRoots());
        Assert.Equal([2, 3], Quadratic.RealRoots());

        // turned upside down, the roots stay where they are
        Assert.Equal([2, 3], (-1 * Quadratic).RealRoots());

        // (x - 1) * (x - 2) * (x - 3) = -6 + 11x - 6x^2 + x^3
        Assert.Equal([1, 2, 3], new Polynomial(-6, 11, -6, 1).RealRoots());
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void RealRoots_ForEveryPairAndTripleOfPlainRoots_FindsThem(double unit)
    {
        // roots that somebody might type in first: 0, negatives, two equal, two 1% apart, and -100 beside 100
        double[] plain = [-100, -3, -1, -0.5, 0, 0.5, 1, 2, 99, 100, 101];
        var pairs = from a in plain from b in plain where a <= b select new[] { a, b };
        var triples = from pair in pairs from c in plain where pair[1] <= c select new[] { pair[0], pair[1], c };

        Assert.All(pairs.Concat(triples), chosen =>
        {
            double[] roots = [.. chosen.Select(root => root * unit)];

            AssertRoots([.. roots.Distinct()], WithRoots(roots), 1e-9 * unit);
        });
    }

    [Fact]
    public void RealRoots_WhenANumberIsSubtractedFirst_FindsWhereTheCurveReachesIt()
    {
        // 6 - 5x + x^2 = 2 where 4 - 5x + x^2 = (x - 1) * (x - 4) = 0
        Assert.Equal([1, 4], (Quadratic - 2).RealRoots());
    }

    [Fact]
    public void RealRoots_WhenTheCurveMissesTheAxis_ReturnsNone()
    {
        Assert.Empty(new Polynomial(5).RealRoots());
        Assert.Empty(new Polynomial(1, 0, 1).RealRoots());
        Assert.Empty(new Polynomial(1, 0, 0, 0, 1).RealRoots());
    }

    [Fact]
    public void RealRoots_WhenPolynomialIsZero_ThrowsCalculationException()
    {
        var error = Assert.Throws<CalculationException>(() => (Quadratic - Quadratic).RealRoots());

        Assert.Contains("Every x is a root", error.Message);
    }

    [Fact]
    public void RealRoots_WhenTheTwoRootsHaveVeryDifferentSizes_KeepsTheDigitsOfBoth()
    {
        // the usual formula gives -7.45e-9 for the small root, which is 25% out
        // the expected value is from Python's mpmath, worked out to 60 digits
        var roots = new Polynomial(1, 1e8, 1).RealRoots();

        Assert.Equal(-1e8, roots[0], 1e-7);
        Assert.Equal(1, roots[1] / -1.0000000000000001e-8, 1e-15);

        // with b below 0, the same happens to the other root
        Assert.Equal(1, new Polynomial(1, -1e8, 1).RealRoots()[0] / 1.0000000000000001e-8, 1e-15);
    }

    [Fact]
    public void RealRoots_WhenRootsRangeFromTinyToHuge_KeepsTheDigitsOfEach()
    {
        double[] expected = [1e-8, 1e-4, 1, 1e4, 1e8];

        var roots = WithRoots(expected).RealRoots();

        Assert.Equal(5, roots.Length);
        for (var i = 0; i < 5; i++)
        {
            Assert.Equal(1, roots[i] / expected[i], 1e-14);
        }
    }

    [Theory]
    [InlineData(1e160)] // its square is above the largest double
    [InlineData(1e-200)] // its square is below the smallest
    public void RealRoots_WhenEveryCoefficientIsScaled_DoNotChange(double scale)
    {
        AssertRoots([2, 3], scale * Quadratic, 1e-15);
        Assert.Empty((scale * new Polynomial(1, 0, 1)).RealRoots());
    }

    [Fact]
    public void RealRoots_WhenDegreeIsLarge_DoesNotOverflow()
    {
        // x^200 - x. Its 170th derivative starts with 200 * 199 * ... * 31, which is above the largest double
        var coefficients = new double[201];
        coefficients[1] = -1;
        coefficients[200] = 1;

        AssertRoots([0, 1], new Polynomial(coefficients), 1e-15);
    }

    [Fact]
    public void RealRoots_WhenDegreeIsAboveTwo_AgreesWithPublishedValues()
    {
        // the fifth Legendre polynomial, times 8. Its roots are the points of Gauss-Legendre integration, from
        // table 25.4 of Abramowitz and Stegun
        AssertRoots(
            [-0.906179845938664, -0.538469310105683, 0, 0.538469310105683, 0.906179845938664],
            new Polynomial(0, 15, 0, -70, 0, 63), 1e-14);

        // the root of x^5 - x - 1 cannot be written with roots and fractions. The expected value is from Python's
        // mpmath, to 20 digits
        AssertRoots([1.1673039782614186843], new Polynomial(-1, -1, 0, 0, 0, 1), 1e-15);
    }

    [Theory]
    [InlineData(new[] { 0.1, 0.1 }, new[] { 0.1 })]
    [InlineData(new[] { 0.1, 0.1, 0.1 }, new[] { 0.1 })]
    [InlineData(new[] { 0.3, 0.3, 0.3, 0.3 }, new[] { 0.3 })]
    [InlineData(new[] { 0.1, 0.1, 0.7 }, new[] { 0.1, 0.7 })]
    [InlineData(new[] { 0.1, 0.1, 0.7, 0.7 }, new[] { 0.1, 0.7 })]
    [InlineData(new[] { -0.1, -0.1, -0.1 }, new[] { -0.1 })]
    [InlineData(new[] { -0.3, -0.1, -0.1, 0.2, 0.3 }, new[] { -0.3, -0.1, 0.2, 0.3 })]
    [InlineData(new double[] { 0, 0, 0 }, new double[] { 0 })]
    public void RealRoots_WhenARootIsRepeated_ListsItOnce(double[] factors, double[] expected)
    {
        // 0.1 and 0.7 are rounded, and so are the coefficients made from them
        AssertRoots(expected, WithRoots(factors), 1e-14);
    }

    [Theory]
    [InlineData(new double[] { 0, 3 }, "0")]
    [InlineData(new double[] { 0, 0, 1 }, "0")]
    [InlineData(new double[] { 0, 1, 1 }, "-1, 0")]
    [InlineData(new double[] { 0, 0, 0, 1 }, "0")]
    [InlineData(new double[] { 0, -3, 2, 1 }, "-3, 0, 1")]
    [InlineData(new double[] { 0, -4, -8, 5 }, "-0.4, 0, 2")]
    [InlineData(new double[] { 0, -1, 0, 16 }, "-0.25, 0, 0.25")] // x * (4x - 1) * (4x + 1)
    [InlineData(new double[] { 0, 0, -1, 0, 16 }, "-0.25, 0, 0.25")] // the same with x^2 in front
    [InlineData(new double[] { -1e-310, 1 }, "1E-310")] // close to 0, but not 0
    public void RealRoots_WhenARootIsZero_IsExactlyZero(double[] coefficients, string expected)
    {
        // -0 as a double equals 0, but prints differently. And bisection towards 0 can stop a little beside it
        Assert.Equal(expected, string.Join(", ", new Polynomial(coefficients).RealRoots()));
    }

    [Fact]
    public void RealRoots_WhenTwoRootsAreClose_SeparatesThemUntilRoundingHidesTheGap()
    {
        AssertRoots([1, 1.000001], WithRoots(1, 1.000001), 1e-9);
        AssertRoots([1, 1.0001, 3], WithRoots(1, 1.0001, 3), 1e-10);

        // halfway between them the curve only reaches 5e-17 below the axis, and the terms that it adds up are near 7
        AssertRoots([1.000000005, 3], WithRoots(1, 1.00000001, 3), 1e-14);

        // three roots need larger gaps. Here both turning points between them count as 0, but that is still one root
        AssertRoots([1.00001, 2], WithRoots(1, 1.00001, 1.00002, 2), 1e-5);
    }

    [Theory]
    [InlineData(new double[] { 99, 100 })]
    [InlineData(new double[] { -101, -100 })]
    [InlineData(new double[] { 1, 99, 100 })]
    [InlineData(new double[] { 198, 199, 200 })] // 0.5% and 1% below 200
    [InlineData(new double[] { 100, 100, 100, 101 })]
    public void RealRoots_WhenOneIsOnePercentFromAnother_FindsEach(double[] factors)
    {
        AssertRoots([.. factors.Distinct()], WithRoots(factors), 1e-6);
    }

    [Fact]
    public void RealRoots_WhenOneIsZero_FindsTheOthersToo()
    {
        // 0 once and twice, with two others from -1 to 1. Sixteenths are exact as a double, and so are the coefficients
        for (var i = -16; i <= 16; i++)
        {
            for (var j = i + 1; j <= 16; j++)
            {
                var (a, b) = (i / 16.0, j / 16.0);
                double[] expected = [.. new[] { a, 0, b }.Distinct().Order()];

                AssertRoots(expected, WithRoots(0, a, b), 1e-14);
                AssertRoots(expected, WithRoots(0, 0, a, b), 1e-14);
            }
        }
    }

    [Fact]
    public void RealRoots_WhenTwoAreCloseToOnePercentApart_FindsBoth()
    {
        // the gap goes from 0.3% to 3%, on both sides of 0
        for (var first = 100; first <= 300; first++)
        {
            for (var gap = 1; gap <= 3; gap++)
            {
                AssertRoots([first, first + gap], WithRoots(first, first + gap), 1e-9);
                AssertRoots([-first - gap, -first, 1], WithRoots(1, -first, -first - gap), 1e-9);
            }
        }
    }

    [Fact]
    public void RealRoots_WhenRoundingJoinsSomeOfThem_ListsOneWithinOnePercentOfEach()
    {
        // four roots within 0.5%, and a fifth that comes closer from either side
        for (var fifth = 590; fifth <= 625; fifth++)
        {
            double[] factors = [606, 607, 608, 609, fifth];
            var roots = WithRoots(factors).RealRoots();

            Assert.All(factors, factor => Assert.Contains(roots, root => Math.Abs(root - factor) < 0.01 * factor));
        }
    }

    [Fact]
    public void RealRoots_WhenTwoPolynomialsAreMultiplied_FindsTheRootsOfBoth()
    {
        var a = new Polynomial(-3, 1, 2);
        var b = new Polynomial(5, -7, -1, 1);

        AssertRoots(a.RealRoots().Concat(b.RealRoots()).Order().ToArray(), a * b, 1e-13);
    }

    [Theory]
    [InlineData(5, 1e-12)]
    [InlineData(10, 1e-8)]
    [InlineData(15, 1e-5)]
    [InlineData(18, 1e-2)]
    public void RealRoots_WhenDegreeRises_LosesDigits(int degree, double tolerance)
    {
        // Wilkinson's polynomials (x - 1) * (x - 2) * ... * (x - n), which are the standard hard case
        var wholeNumbers = Enumerable.Range(1, degree).Select(i => (double)i).ToArray();

        AssertRoots(wholeNumbers, WithRoots(wholeNumbers), tolerance);
    }

    [Theory]
    [InlineData(10)]
    [InlineData(30)]
    [InlineData(37)]
    public void RealRoots_WhenRoundingLeavesTwoDigits_FindsEveryRootAndTurningPoint(int degree)
    {
        // T_n(cos(t)) = cos(n * t), which is 0 at t = pi/2n, 3pi/2n, 5pi/2n and so on
        var expected = Enumerable.Range(1, degree).Select(i => -Math.Cos((2 * i - 1) * Math.PI / (2 * degree)));

        AssertRoots([.. expected], Chebyshev(degree), 1e-2);

        // the derivative is n * sin(n * t) / sin(t), which is 0 at t = pi/n, 2pi/n, up to (n - 1)pi/n
        var turningPoints = Enumerable.Range(1, degree - 1).Select(i => -Math.Cos(i * Math.PI / degree));

        AssertRoots([.. turningPoints], Chebyshev(degree).Derivative(), 1e-2);
    }

    [Fact]
    public void RealRoots_WhenRoundingHidesSomeOfThem_ThrowsAndDoesNotReturnFewer()
    {
        // without the check these have 30, 10 and 14 roots, and not 40, 20 and 19
        double[] wholeNumbers = [.. Enumerable.Range(1, 20).Select(i => (double)i)];

        var error = Assert.Throws<CalculationException>(() => Chebyshev(40).RealRoots());
        Assert.StartsWith("Rounding could change the root near ", error.Message);

        Assert.Throws<CalculationException>(() => WithRoots(wholeNumbers).RealRoots());
        Assert.Throws<CalculationException>(() => WithRoots(wholeNumbers[..19]).RealRoots());
        Assert.Throws<CalculationException>(() => WithRoots(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1).RealRoots());

        // 1.025 would be missing. 1% below 1 the curve is clear, and only 1% above is it hidden
        Assert.Throws<CalculationException>(() => WithRoots(1, 1, 1, 1, 1, 1.025, 1.075).RealRoots());

        // 1.0125 would be missing. The curve is clear at 1.005 and hidden again at 1.01
        Assert.Throws<CalculationException>(() => WithRoots(1, 1, 1, 1, 1, 1.0125).RealRoots());
    }

    [Fact]
    public void RealRoots_WhenRoundingHidesTurningPointsOfADerivative_FindsEveryRoot()
    {
        // from -1 to 1, T_46 is at most 1 and moves the roots of 10,000 * T_4 by less than 3e-5. If the derivatives
        // join their hidden points, two of the four are lost, and the other two pass every check
        AssertRoots(Chebyshev(4).RealRoots(), 10_000 * Chebyshev(4) + Chebyshev(46), 3e-5);
    }

    [Fact]
    public void RealRoots_WhenOnlyATurningPointIsHidden_StillFindsThem()
    {
        // (x - 1/2)^8 is flat around 1/2, so rounding hides where it turns. (x - 1/2)^8 = 3 is far from there
        var offset = Math.Pow(3, 1 / 8.0);

        AssertRoots(
            [0.5 - offset, 0.5 + offset], WithRoots(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5) - 3, 1e-13);
    }

    [Fact]
    public void RealRoots_WhenOneCoefficientMovesByTheTenthDigit_AgreesWithWilkinson()
    {
        // Wilkinson took 2^-23 from the -210 in front of x^19, and 10 of the 20 real roots became complex
        // these are the others, from his book Rounding Errors in Algebraic Processes (1963)
        var twenty = WithRoots(Enumerable.Range(1, 20).Select(i => (double)i).ToArray());
        var change = new double[20];
        change[19] = -Math.Pow(2, -23);

        AssertRoots(
            [1, 2, 3, 4, 5, 6.000006944, 6.999697234, 8.007267603, 8.917250249, 20.846908101],
            twenty + new Polynomial(change), 1e-3);
    }

    // ----- fitting ------

    [Fact]
    public void Constructor_WhenGivenALeastSquaresAnswer_IsTheFittedCurve()
    {
        // the squares of 1, 2, 3, 4 and 5 in the years 2021 to 2025. Counting years from 2023 keeps the powers small
        double[] years = [2021, 2022, 2023, 2024, 2025];
        double[] values = [1, 4, 9, 16, 25];

        var powers = Matrix<double>.Create(5, 3, (i, j) => Math.Pow(years[i] - 2023, j));
        var fit = new Polynomial(Qr<double>.Factorize(powers).SolveClosest(Vector<double>.From(values)).AsSpan());

        // (x + 3)^2 = 9 + 6x + x^2, so 2026 gives 36
        AssertClose([9, 6, 1], Vector<double>.From(fit.Coefficients), 1e-13);
        Assert.Equal(36, fit.At(2026 - 2023), 1e-12);
    }

    /// <summary>(x - first) * (x - second) and so on.</summary>
    internal static Polynomial WithRoots(params double[] roots)
    {
        return roots.Aggregate(new Polynomial(1), (product, root) => product * new Polynomial(-root, 1));
    }

    /// <summary>The coefficients of T_n, from T_(n+1) = 2x * T_n - T_(n-1).</summary>
    private static Polynomial Chebyshev(int degree)
    {
        var (before, current) = (new Polynomial(1), new Polynomial(0, 1));
        for (var n = 1; n < degree; n++)
        {
            (before, current) = (current, new Polynomial(0, 2) * current - before);
        }

        return current;
    }

    private static void AssertRoots(double[] expected, Polynomial polynomial, double tolerance)
    {
        AssertClose(expected, Vector<double>.From(polynomial.RealRoots()), tolerance);
    }
}
