using System.Runtime.CompilerServices;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

/// <summary>
/// The special functions against mpmath, which has 40 digits. The points are the ends of what each function takes, and
/// the two sides of every place where it goes from one formula to another, as an error likes to hide there.
/// </summary>
/// <remarks>The accuracies are those that the summaries and the remarks promise.</remarks>
public class SpecialFunctionTableTests
{
    // the doubles on both sides of 1
    private const double AboveOne = 1 + 2.220446049250313e-16;
    private const double BelowOne = 1 - 1.1102230246251565e-16;

    [Fact]
    public void GammaFunction_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        // near 1 and 2 the log is close to 0, and 14 decimal places are right
        AssertTable(GammaFunction.Log, 1e-14, [
            (2.2250738585072014e-308, 708.3964185322641), (1e-14, 32.236191301916634),
            (0.979, 0.012488001158948575), (0.981, 0.011266792318938084), (1, 0),
            (AboveOne, -1.2816762426960008e-16), (1.5, -0.12078223763524522), (1.979, -0.00873563529267807),
            (1.981, -0.007916027097835857), (2.021, 0.009020059221806397), (14.999, 25.18854687054693),
            (15, 25.19122118273868), (1e6, 12815504.569147611), (1e300, 6.897755278982137e302)], smallest: 1);

        AssertTable(GammaFunction.Digamma, 1e-14, [
            (-999999999999999.5, 34.538776394910684), (-1.5, 0.7031566406452432), (-1e-300, 9.999999999999999e299),
            (1e-300, -9.999999999999999e299), (1e-14, -100000000000000.58), (1, -0.5772156649015329),
            (14.999, 2.6742777210575355), (15, 2.6743466616607936), (1e6, 13.815510057964191),
            (1e300, 690.7755278982137)], smallest: 1);

        AssertTable(GammaFunction.Trigamma, 1e-14, [
            (-999999.5, 9.869603401089359), (-1.5, 9.379246644989124), (-1e-150, 1e300), (1e-150, 1e300),
            (1e-14, 1e28), (1, 1.6449340668482264), (14.999, 0.06894297877766278), (15, 0.0689382278476838),
            (1e6, 1.0000005000001667e-6), (1e300, 1e-300)]);
    }

    [Fact]
    public void IncompleteGamma_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        // the method changes at x = shape + 1, at a shape of 1, and at a shape of 5e7
        AssertTable(GammaFunction.RegularizedLower, 1e-12, [
            (1e-14, 1e-300, 0.999999999993098), (1e-14, 1, 0.9999999999999978), (1e-14, 1.01, 0.9999999999999979),
            (0.999, 1.998, 0.8646148705337239), (0.999, 2, 0.8648854678886467), (1.001, 2, 0.8644438170762792),
            (1.001, 2.002, 0.8647145607897464), (3, 3.99, 0.7604277771626348), (3, 4.01, 0.7633582854899842),
            (1e6, 1e6, 0.5001329807608725), (49999999, 5e7, 0.5000752252777144), (5e7, 5e7, 0.5000188063194537),
            (5e7, 502e5, 1), (5e7, 498e5, 9.255324226149335e-177), (1e10, 1e10, 0.5000013298076014),
            (1e10, 10002e6, 1)]);

        AssertTable(GammaFunction.RegularizedUpper, 1e-12, [
            (1e-300, 1, 2.193839343955203e-301), (1e-14, 1e-300, 6.901983122309303e-12),
            (1e-14, 1, 2.193839343955225e-15), (1e-14, 1.01, 2.157416237944922e-15),
            (0.999, 1.998, 0.13538512946627612), (0.999, 2, 0.13511453211135327), (1.001, 2, 0.1355561829237209),
            (1.001, 2.002, 0.13528543921025354), (3, 3.99, 0.23957222283736518), (3, 4.01, 0.23664171451001587),
            (1e6, 1e6, 0.4998670192391274), (49999999, 5e7, 0.4999247747222856), (5e7, 5e7, 0.49998119368054633),
            (5e7, 502e5, 7.81431843838827e-176), (5e7, 498e5, 1), (1e10, 1e10, 0.4999986701923987),
            (1e10, 10002e6, 2.8280292121226306e-89)]);
    }

    [Fact]
    public void IncompleteBeta_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        // two parameters below 1e-16 have a formula of their own. The mean of 2 and 3 is 0.4, and the method changes at
        // 3 / 7. With both at 1e10 rounding x would cost more, but these x are exact enough for 12 digits
        AssertTable(BetaFunction.Regularized, 1e-12, [
            (1e-17, 1e-17, 0.3, 0.5), (1e-15, 1e-15, 0.3, 0.49999999999999956),
            (0.001, 2, 1e-300, 0.5016884208608996), (0.5, 0.5, 1e-300, 6.366197723675813e-151),
            (2, 3, 0.42, 0.55904688), (2, 3, 0.43, 0.57590803), (1, 1e6, 1e-6, 0.6321207427683548),
            (1e6, 1e6, 0.5, 0.5), (1e6, 1e6, 0.502, 0.9999999922923551), (1e10, 1e10, 0.50001, 0.9976611325111907)]);
    }

    [Fact]
    public void ErrorFunction_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(ErrorFunction.Erf, 5e-15, [
            (1e-300, 1.1283791670955126e-300), (1e-14, 1.1283791670955125e-14), (1.249, 0.922663311315066),
            (1.251, 0.923136353895032), (5, 0.9999999999984626)]);

        AssertTable(ErrorFunction.Erfc, 5e-15, [
            (-1.251, 1.9231363538950321), (-1.249, 1.922663311315066), (1e-14, 0.9999999999999887),
            (1.249, 0.077336688684934), (1.251, 0.07686364610496797), (6, 2.1519736712498913e-17),
            (15, 7.212994172451207e-100), (26, 5.663192408856143e-296)]);

        AssertTable(ErrorFunction.Dawson, 5e-15, [
            (1e-300, 1e-300), (1, 0.5380795069127684), (6.499, 0.07788010259609225), (6.501, 0.07785553930181828),
            (1e6, 5.0000000000025e-7), (1e300, 5e-301), (24, 0.020851465124759393)]);
    }

    [Fact]
    public void ExponentialIntegral_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(ExponentialIntegral.E1, 5e-15, [
            (1e-300, 690.1983122333122), (1e-14, 31.658975637015118), (0.999, 0.21975218202294455),
            (1.001, 0.2190164225274689), (30, 3.0215520106888124e-15), (700, 1.406518766234033e-307)]);

        AssertTable(ExponentialIntegral.Ei, 5e-15, [
            (-700, -1.406518766234033e-307), (-1.001, -0.2190164225274689), (-0.999, -0.21975218202294455),
            (-1e-300, -690.1983122333122), (1e-300, -690.1983122333122), (1, 1.8951178163559368),
            (39.99, 5981157892009202), (40.01, 6098852391355211), (700, 1.4509787360525608e301)]);

        AssertTable(ExponentialIntegral.LogarithmicIntegral, 1e-13, [
            (1e-300, -1.4455586289196509e-303), (0.5, -0.37867104306108795), (BelowOne, -36.15958490477557),
            (AboveOne, -35.46643772421562), (2, 1.045163780117493), (1e10, 455055614.5866231),
            (1e300, 1.4497500526693365e297)]);
    }

    [Fact]
    public void TrigonometricIntegral_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(TrigonometricIntegral.Si, 5e-15, [
            (1e-300, 1e-300), (2.999, 1.8486053151274693), (3.001, 1.8486993951939796), (100, 1.5622254668890563)]);

        AssertTable(TrigonometricIntegral.Ci, 5e-15, [
            (1e-300, -690.1983122333122), (2.999, 0.11995981493843474), (3.001, 0.11929982003670943),
            (100, -0.005148825142610492)]);

        AssertTable(TrigonometricIntegral.FresnelS, 5e-15, [
            (1e-100, 5.235987755982989e-301), (1.499, 0.6978854657467206), (1.501, 0.6971201007472102),
            (100, 0.49681690114783755)]);

        AssertTable(TrigonometricIntegral.FresnelC, 5e-15, [
            (1e-100, 1e-100), (1.499, 0.4461859536292289), (1.501, 0.444338201803686), (100, 0.4999998986788179)]);
    }

    [Fact]
    public void ZetaFunction_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(ZetaFunction.Riemann, 1e-14, [
            (-261, double.NegativeInfinity), (-50.5, 2.3990942381357322e24), (-0.101, -0.416484021126218),
            (-0.099, -0.41797356891017945), (0, -0.5), (BelowOne, -9007199254740991), (AboveOne, 4503599627370497),
            (2, 1.6449340668482264), (59.9, 1), (60.1, 1), (-0.0011, -0.4989903801285479), (40, 1.0000000000009095)]);
    }

    [Fact]
    public void AiryFunction_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(AiryFunction.Ai, 1e-14, [
            (-1e12, -0.00042921836070697696), (-1.001, 0.535570775988095), (-0.999, 0.5355504550357688),
            (0, 0.3550280538878172), (0.999, 0.13545163140435457), (1.001, 0.13513333651380935),
            (100, 2.6344821520881846e-291)]);

        AssertTable(AiryFunction.Bi, 1e-14, [
            (-1e12, -0.0003661713874892549), (-1.001, 0.10340496195327721), (-0.999, 0.10458971304332998),
            (0, 0.6149266274460007), (0.999, 1.2064917623747606), (1.001, 1.2083566349548327),
            (100, 6.041223996670201e288)]);

        AssertTable(AiryFunction.AiDerivative, 1e-14, [
            (-1e12, 366.1713874892549), (-1.001, -0.0096247334585907), (-0.999, -0.010695855053428736),
            (0, -0.2588194037928068), (0.999, -0.15928274561010225), (1.001, -0.15901216083847733),
            (100, -2.6351403616044097e-290)]);

        AssertTable(AiryFunction.BiDerivative, 1e-14, [
            (-1e12, -429.21836070697697), (-1.001, 0.5924793794083868), (-0.999, 0.5922713850589757),
            (0, 0.4482883573538264), (0.999, 0.9312295792157776), (1.001, 0.9336444274297819),
            (100, 6.039712745310603e289)]);
    }

    [Fact]
    public void BesselFunction_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(BesselFunction.J, 1e-13, [
            (0, 9.9e-9, 1), (0, 1.01e-8, 1), (2.5, 9.9e-9, 5.187245336576042e-22),
            (2.5, 1.01e-8, 5.453210181375134e-22), (3, 2.99, 0.30728951417958317), (3, 3.01, 0.3108300293790964),
            (50, 1, 2.9060049481732392e-80), (1e6, 1e6, 0.004473073183377774)]);

        AssertTable(BesselFunction.Y, 1e-13, [
            (0, 1e-300, -439.8351636227653), (1, 1e-300, -6.366197723675813e299), (0.5, 9.9e-9, -8019.041558183678),
            (0.5, 1.01e-8, -7939.248114932144), (2.5, 9.9e-9, -2.4545581751403977e20),
            (2.5, 1.01e-8, -2.3348440686987975e20), (50, 1, -2.191142812605339e77)]);

        AssertTable(BesselFunction.LogI, 1e-13, [
            (0, 9.9e-9, 2.4502499999999997e-17), (0, 0.999, 0.23546814575168273), (0, 1.001, 0.23636092560870606),
            (2.5, 9.9e-9, -49.010669253261604), (2.5, 1.01e-8, -48.96066758649493), (50, 1, -183.13022425000767),
            (2.5, 1000, 995.6241823273065), (1e6, 1e6, 532831.9753729594), (1e6, 2e8, 199997489.52934954)]);

        AssertTable(BesselFunction.LogK, 1e-13, [
            (0, 1e-300, 6.537982733881035), (2.5, 1e-300, 1728.2632233868471), (0, 1, -0.8650643989067881),
            (50, 1, 178.524854024081), (2.5, 1000, -1003.2250877868441), (1e6, 1, 13508651.056560127),
            (1e6, 1e6, -532846.8306042883)]);
    }

    [Fact]
    public void EllipticIntegral_AtTheEndsAndWhereTheMethodChanges_MatchesMpmath()
    {
        AssertTable(EllipticIntegral.K, 5e-15, [
            (-1e300, 3.4677405831022676e-148), (-1e6, 0.00829404781659062), (0, 1.5707963267948966),
            (0.5, 1.8540746773013719), (0.999999, 8.294051463601063), (BelowOne, 19.75469464595844)]);

        AssertTable(EllipticIntegral.E, 1e-14, [
            (-1e300, 1e150), (-1e6, 1000.0043970243486), (0, 1.5707963267948966), (0.5, 1.3506438810476755),
            (0.999999, 1.0000038970261722), (BelowOne, 1.000000000000001), (1, 1)]);
    }

    /// <summary>
    /// The error may be this share of the value, or of the smallest size, for a function whose error is a number of
    /// decimal places close to 0.
    /// </summary>
    private static void AssertTable(
        Func<double, double> function,
        double accuracy,
        (double X, double Expected)[] rows,
        double smallest = 0,
        [CallerArgumentExpression(nameof(function))] string name = "") =>
        Assert.All(rows, row => AssertClose($"{name}({row.X:R})", row.Expected, function(row.X), accuracy, smallest));

    private static void AssertTable(
        Func<double, double, double> function,
        double accuracy,
        (double First, double X, double Expected)[] rows,
        [CallerArgumentExpression(nameof(function))] string name = "") =>
        Assert.All(rows, row => AssertClose(
            $"{name}({row.First:R}, {row.X:R})", row.Expected, function(row.First, row.X), accuracy));

    private static void AssertTable(
        Func<double, double, double, double> function,
        double accuracy,
        (double A, double B, double X, double Expected)[] rows,
        [CallerArgumentExpression(nameof(function))] string name = "") =>
        Assert.All(rows, row => AssertClose(
            $"{name}({row.A:R}, {row.B:R}, {row.X:R})", row.Expected, function(row.A, row.B, row.X), accuracy));

    private static void AssertClose(
        string call, double expected, double actual, double accuracy, double smallest = 0)
    {
        if (actual == expected) return;

        var error = Math.Abs(actual - expected) / Math.Max(Math.Abs(expected), smallest);
        Assert.True(
            error <= accuracy, $"{call} is {actual:R}, but should be {expected:R}. That is off by {error:0.0e0}");
    }
}
