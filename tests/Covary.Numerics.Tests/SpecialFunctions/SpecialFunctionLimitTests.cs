using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

/// <summary>
/// The first and the last number that each special function takes. The one beside it is refused, because the function
/// is infinite or has no value there, or because too few digits would be right.
/// </summary>
/// <remarks>Expected values are from mpmath, or are an end where the answer is a plain number.</remarks>
public class SpecialFunctionLimitTests
{
    private const double Tiny = double.Epsilon; // the smallest double above 0
    private static readonly double AboveOne = Math.BitIncrement(1.0);

    [Fact]
    public void GammaFunctions_TakeEveryNumberButTheirPoles()
    {
        AssertLimit(GammaFunction.Log, [(1e-308, 709.19620864216607)], [0, -Tiny]);

        // next to -1 they go as -1 / h and 1 / h^2, for a distance h. Up to 4.5e15 a double can hold a half
        var (right, left) = (Math.BitIncrement(-1.0), Math.BitDecrement(-1.0));
        double[] poles = [0, -1, -2, -1e15, -1e300];
        AssertLimit(
            GammaFunction.Digamma,
            [(right, -9007199254740991.6), (left, 4503599627370496.4), (-1e15 + 0.5, 34.538776394910684)], poles);
        AssertLimit(
            GammaFunction.Trigamma,
            [(right, 8.1129638414606682e31), (left, 2.0282409603651670e31), (-1e15 + 0.5, 9.8696044010893576)], poles);
    }

    [Fact]
    public void IncompleteGammaAndBeta_TakeBothEndsOfTheRange()
    {
        AssertLimit(x => GammaFunction.RegularizedLower(2, x), [(0, 0), (double.PositiveInfinity, 1)], [-Tiny]);
        AssertLimit(x => GammaFunction.RegularizedUpper(2, x), [(0, 1), (double.PositiveInfinity, 0)], [-Tiny]);
        AssertLimit(shape => GammaFunction.RegularizedLower(shape, 1), [(Tiny, 1), (double.MaxValue, 0)], [0, -Tiny]);
        AssertLimit(shape => GammaFunction.RegularizedUpper(shape, 1), [(double.MaxValue, 1)], [0, -Tiny]);

        AssertLimit(x => BetaFunction.Regularized(2, 3, x), [(0, 0), (1, 1)], [-Tiny, AboveOne]);
        AssertLimit(a => BetaFunction.Regularized(a, 3, 0.5), [(Tiny, 1)], [0, -Tiny]);
        AssertLimit(b => BetaFunction.Regularized(3, b, 0.5), [(Tiny, 0)], [0, -Tiny]);
    }

    [Fact]
    public void IncompleteBeta_WhenBothParametersAreAboveAMillion_IsRefusedFromTenToTheTwentiethOn()
    {
        Assert.Equal(1, BetaFunction.Regularized(1_000_001, 1e20, 1e-14) / 0.4997340385177053, 1e-9);
        Assert.Equal(1, BetaFunction.Regularized(1e6, 1e22, 1e-16) / 0.50013298076090415, 1e-9);

        var next = Math.BitIncrement(1e20);
        var error = Assert.Throws<CalculationException>(() => BetaFunction.Regularized(1_000_001, next, 1e-14));
        Assert.Throws<CalculationException>(() => BetaFunction.Regularized(next, 1_000_001, 0.5));
        Assert.Contains("With both above a million, neither can be above 1e20", error.Message);
    }

    [Fact]
    public void BesselFunctions_TakeOrdersUpToAMillion()
    {
        const double Last = 1_000_000;
        double[] refused = [-Tiny, Math.BitIncrement(Last)];

        AssertLimit(order => BesselFunction.J(order, Last), [(Last, 0.0044730731833777743)], refused);
        AssertLimit(order => BesselFunction.LogI(order, Last), [(Last, 532831.97537295943)], refused);
        AssertLimit(order => BesselFunction.LogK(order, Last), [(Last, -532846.83060428823)], refused);
        AssertLimit(order => BesselFunction.Y(order, Last), [], refused);

        // Y and K are infinite at 0, and are not worked out below 1e-300
        double[] tooSmall = [0, -1, Math.BitDecrement(1e-300)];
        AssertLimit(x => BesselFunction.Y(1, x), [(1e-300, -6.3661977236758134e299)], tooSmall);
        AssertLimit(x => BesselFunction.LogK(1, x), [(1e-300, 690.77552789821371)], tooSmall);
        AssertLimit(x => BesselFunction.J(0, x), [(0, 1), (Tiny, 1)], [-Tiny]);
        AssertLimit(x => BesselFunction.LogI(0, x), [(0, 0)], [-Tiny]);
    }

    [Fact]
    public void AiryFunctions_TakeNumbersFromMinusTenToTheTwelfth()
    {
        // for a lower x too few digits of the angle of the wave are left
        double[] refused = [Math.BitDecrement(-1e12), double.NegativeInfinity, double.PositiveInfinity];

        AssertLimit(AiryFunction.Ai, [(-1e12, -0.00042921836070697696), (1e300, 0)], refused);
        AssertLimit(AiryFunction.Bi, [(-1e12, -0.0003661713874892549)], refused);
        AssertLimit(AiryFunction.AiDerivative, [(-1e12, 366.1713874892549), (1e300, 0)], refused);
        AssertLimit(AiryFunction.BiDerivative, [(-1e12, -429.21836070697697)], refused);
    }

    [Fact]
    public void EllipticIntegrals_TakeASquaredModulusUpToOne()
    {
        // K(1) is infinite, and so is F(angle, 1) from a quarter turn on
        var nearlyAQuarter = Math.BitDecrement(Math.PI / 2);
        AssertLimit(EllipticIntegral.K, [(Math.BitDecrement(1.0), 19.754694645958439)], [1, AboveOne]);
        AssertLimit(EllipticIntegral.E, [(1, 1)], [AboveOne]);
        AssertLimit(m => EllipticIntegral.F(0, m), [(1, 0)], [AboveOne]);
        AssertLimit(angle => EllipticIntegral.F(angle, 1), [(1.5, 3.3406775427983110)], [Math.PI / 2, -Math.PI / 2]);
        AssertLimit(angle => EllipticIntegral.E(angle, 1), [(nearlyAQuarter, 1), (Math.PI / 2, 1)], [double.NaN]);
        AssertLimit(m => EllipticFunction.Jacobi(1, m).Sn, [(1, Math.Tanh(1))], [AboveOne]);
    }

    [Fact]
    public void IntegralsWithAPole_TakeTheNumbersBesideIt()
    {
        AssertLimit(ExponentialIntegral.E1, [(Tiny, 743.86285625647973)], [0, -Tiny]);
        AssertLimit(ExponentialIntegral.Ei, [(Tiny, -743.86285625647973), (-Tiny, -743.86285625647973)], [0]);
        AssertLimit(TrigonometricIntegral.Ci, [(Tiny, -743.86285625647973)], [0, -Tiny]);

        // log(1 + h) is h, so li(1 + h) is Ei(h), which is close to log(h) + 0.5772
        AssertLimit(
            ExponentialIntegral.LogarithmicIntegral,
            [(0, 0), (Math.BitDecrement(1.0), -36.159584904775569), (AboveOne, -35.466437724215623)], [1, -Tiny]);
        AssertLimit(
            ZetaFunction.Riemann,
            [(Math.BitDecrement(1.0), -9007199254740991.4), (AboveOne, 4503599627370496.6)], [1, double.NaN]);
    }

    [Fact]
    public void Polynomials_StartAtDegreeZero()
    {
        foreach (var family in new Func<int, double, double>[]
                 {
                     OrthogonalPolynomial.Legendre, OrthogonalPolynomial.Chebyshev,
                     OrthogonalPolynomial.Hermite, OrthogonalPolynomial.Laguerre
                 })
        {
            Assert.Equal(1, family(0, 0.3));
            Assert.Throws<ArgumentOutOfRangeException>("degree", () => family(-1, 0.3));
        }
    }

    private static void AssertLimit(
        Func<double, double> function, (double X, double Expected)[] allowed, double[] refused)
    {
        Assert.All(allowed, row =>
            Assert.Equal(row.Expected, function(row.X), 1e-12 * Math.Abs(row.Expected)));
        Assert.All(refused, x => Assert.Throws<ArgumentOutOfRangeException>(() => function(x)));
    }
}
