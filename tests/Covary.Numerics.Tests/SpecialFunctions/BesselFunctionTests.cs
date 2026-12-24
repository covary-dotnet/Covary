using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class BesselFunctionTests
{
    [Fact]
    public void JAndI_WhenXIsSmall_MatchTheFirstTermsByHand()
    {
        // J(0, x) = 1 - (x/2)^2 + (x/2)^4 / 4 - ..., and I has the same terms, all added
        // at x = 0.2 that is 1 - 0.01 + 0.000025. The next term, 0.1^6 / 36, is 3e-8
        Assert.Equal(0.990025, BesselFunction.J(0, 0.2), 3e-8);
        Assert.Equal(1.010025, BesselFunction.I(0, 0.2), 3e-8);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(3)]
    [InlineData(40)]
    public void All_WhenTheOrderIsOneHalf_AreSinesAndExponentials(double x)
    {
        var height = Math.Sqrt(2 / (Math.PI * x));

        Assert.Equal(height * Math.Sin(x), BesselFunction.J(0.5, x), 1e-14 * height);
        Assert.Equal(-height * Math.Cos(x), BesselFunction.Y(0.5, x), 1e-14 * height);
        Assert.Equal(1, BesselFunction.I(0.5, x) / (height * Math.Sinh(x)), 1e-13);
        Assert.Equal(1, BesselFunction.K(0.5, x) / (Math.PI / 2 * height * Math.Exp(-x)), 1e-13);
    }

    [Theory]
    [InlineData(1, 1e-5, 4.99999999993750041e-6, -63661.9772753654799)]
    [InlineData(0, 2.5, -0.0483837764681979963, 0.498070359615231888)]
    [InlineData(2.7, 8, -0.27951355039658613, -0.0780269613128507902)]
    [InlineData(3, 25.1, 0.0959240403499265995, 0.127825928377171889)]
    [InlineData(10, 1, 2.63061512368745321e-10, -121618014.278689189)] // the order is far above x
    [InlineData(100, 20, 3.96175509433625177e-59, -8.20026481446819304e55)]
    [InlineData(50, 50, 0.121409021897615064, -0.210316554643977408)]
    [InlineData(20, 300, -0.00648115168876276896, -0.0456594898500582056)]
    [InlineData(0, 1e6, 0.000331043013739873741, -0.000725968522335179166)]
    public void JAndY_WhenComparedWithHighPrecisionValues_KeepTheirDigits(double order, double x, double j, double y)
    {
        // expected values are to 40 digits, from Python's mpmath
        Assert.Equal(1, BesselFunction.J(order, x) / j, 2e-14);
        Assert.Equal(1, BesselFunction.Y(order, x) / y, 2e-14);
    }

    [Fact]
    public void J_WhenXIsNextToAZero_IsRightToTheHeightOfTheWave()
    {
        // from mpmath, at the double nearest to the first zero
        Assert.Equal(-6.10876525973673e-17, BesselFunction.J(0, 2.404825557695773), 2e-15);
    }

    [Theory]
    [InlineData(0, 1e-5, 1.000000000025, 11.6288569809443622)]
    [InlineData(1, 2, 1.59063685463732906, 0.139865881816522427)]
    [InlineData(2.7, 8, 263.901997730281135, 0.000224562619140299718)]
    [InlineData(100, 20, 2.87031932164287725e-58, 1.7081356456876033e55)]
    [InlineData(0, 300, 4.47584736793505212e128, 3.72369485488914326e-132)]
    public void IAndK_WhenComparedWithHighPrecisionValues_KeepTheirDigits(double order, double x, double i, double k)
    {
        // from mpmath, as above
        Assert.Equal(1, BesselFunction.I(order, x) / i, 5e-13);
        Assert.Equal(1, BesselFunction.K(order, x) / k, 5e-13);
    }

    [Theory]
    [InlineData(0, 1e6, 999992.173306312813, -1000006.68196405134)]
    [InlineData(500, 1, -2957.90354973838074, 2950.9957924593946)]
    [InlineData(2.5, 1e4, 9994.47559126580724, -10004.3790788483434)]
    public void LogIAndLogK_WhenIAndKAreOutOfRange_StillHaveAValue(double order, double x, double logI, double logK)
    {
        // from mpmath, as above
        Assert.Equal(1, BesselFunction.LogI(order, x) / logI, 1e-14);
        Assert.Equal(1, BesselFunction.LogK(order, x) / logK, 1e-14);
    }

    [Theory]
    [InlineData(1e-150, 2.50000000000000003e-301)]
    [InlineData(1e-20, 2.49999999999999973e-41)]
    [InlineData(1e-9, 2.50000000000000031e-19)]
    [InlineData(1e-8, 2.50000000000000009e-17)]
    [InlineData(1e-5, 2.49999999998437541e-11)]
    [InlineData(0.011983, 3.58977500872421836e-5)]
    [InlineData(0.2, 9.97511054134297129e-3)]
    [InlineData(0.99999, 0.235909894625237043)]
    [InlineData(1, 0.235914358507178649)]
    [InlineData(1.00001, 0.235918822424554908)]
    public void LogI_WhenTheOrderIsZeroAndXIsSmall_KeepsItsDigits(double x, double expected)
    {
        // Expected values from the power series for I(0, x), evaluated with Python Decimal
        // at 400-digit precision using the same binary64 inputs as this test.
        Assert.Equal(1, BesselFunction.LogI(0, x) / expected, 2e-14);
    }

    [Fact]
    public void LogI_WhenTheValueIsSubnormal_ReturnsTheRoundedValue()
    {
        Assert.Equal(double.Epsilon, BesselFunction.LogI(0, 2 * Math.Sqrt(double.Epsilon)));
        Assert.Equal(0, BesselFunction.LogI(0, 0));
        Assert.Equal(0, BesselFunction.LogI(0, double.Epsilon));
    }

    [Theory]
    [InlineData(1e-12, 1e-9, -2.08391971026056456e-11)] // 1 + 1e-12 has lost most digits of the order
    [InlineData(0.001, 0.1, 0.000076606949099027727)]
    [InlineData(0.0199, 0.4, 0.0179814282748860372)] // the method changes at order 0.02
    [InlineData(0.0201, 0.4, 0.0177609913371040638)]
    [InlineData(0.0199, 1e-200, -9.16691829660169156)]
    public void LogI_WhenTheOrderIsCloseToZero_KeepsItsDigits(double order, double x, double expected)
    {
        // from mpmath. At order 0.001 two parts of 0.003 almost cancel, which costs 2 digits
        Assert.Equal(1, BesselFunction.LogI(order, x) / expected, 1e-13);
    }

    [Fact]
    public void LogIAndLogK_WhenTheOrderIsSmall_FollowTheirWronskian()
    {
        // I(v) * K(v + 1) + I(v + 1) * K(v) = 1 / x. The method for I changes at order 0.02 and at x = 1
        var random = new Random(1);
        for (var i = 0; i < 500; i++)
        {
            var v = 0.04 * random.NextDouble();
            var x = Math.Pow(10, 3 * random.NextDouble() - 2.5);

            var first = Math.Exp(BesselFunction.LogI(v, x) + BesselFunction.LogK(v + 1, x));
            var second = Math.Exp(BesselFunction.LogI(v + 1, x) + BesselFunction.LogK(v, x));
            Assert.Equal(1, x * (first + second), 1e-13);
        }
    }

    [Fact]
    public void JAndI_WhenComparedWithTheirIntegrals_Agree()
    {
        // Bessel's integral, for a whole order n: the mean of cos(n * t - x * sin(t)) for t from 0 to pi
        // for I it is the mean of exp(x * cos(t)) * cos(n * t)
        var random = new Random(1);
        for (var i = 0; i < 20; i++)
        {
            var n = random.Next(10);
            var x = 0.1 + 10 * random.NextDouble();
            var j = Integral.Between(t => Math.Cos(n * t - x * Math.Sin(t)), 0, Math.PI) / Math.PI;
            var modified = Integral.Between(t => Math.Exp(x * Math.Cos(t)) * Math.Cos(n * t), 0, Math.PI) / Math.PI;

            Assert.Equal(j, BesselFunction.J(n, x), 1e-10);
            Assert.Equal(modified, BesselFunction.I(n, x), 1e-10 * Math.Exp(x));
        }
    }

    [Fact]
    public void JAndI_WhenTheOrderCrossesX_FollowTheirRecurrences()
    {
        // J(v - 1) + J(v + 1) = 2 * v / x * J(v), and I(v - 1) - I(v + 1) = 2 * v / x * I(v)
        // the method for J changes where the order passes x, so take the three from both sides of it
        var random = new Random(1);
        for (var i = 0; i < 200; i++)
        {
            var x = 2 + 50 * random.NextDouble();
            var v = x + 2 * random.NextDouble() - 1;

            var j = 2 * v / x * BesselFunction.J(v, x);
            Assert.Equal(j, BesselFunction.J(v - 1, x) + BesselFunction.J(v + 1, x), 1e-13);

            var modified = 2 * v / x * BesselFunction.I(v, x);
            var difference = BesselFunction.I(v - 1, x) - BesselFunction.I(v + 1, x);
            Assert.Equal(1, difference / modified, 1e-12);
        }
    }

    [Fact]
    public void K_WhenTheOrderIsThreeHalves_GivesTheMaternKernel()
    {
        // 2^(1 - v) / gamma(v) * z^v * K(v, z) is the Matern kernel. For v = 3/2 it is (1 + z) * exp(-z)
        const double V = 1.5;
        const double Z = 0.8;
        var logScale = (1 - V) * Math.Log(2) - GammaFunction.Log(V) + V * Math.Log(Z);

        Assert.Equal((1 + Z) * Math.Exp(-Z), Math.Exp(logScale + BesselFunction.LogK(V, Z)), 1e-14);
    }

    [Theory]
    [InlineData(2, 1e-150, 1.25e-301, -1.27323954473516267e300)]
    [InlineData(1.5, 1e-100, 2.65961520267621793e-151, -7.97884560802865332e149)]
    [InlineData(0.3, 1e-9, 0.00180580447179267693, -587.566705762157151)] // J is not tiny here
    [InlineData(0.6, 1e-9, 2.93954413485748678e-6, -180475.765165373936)]
    [InlineData(28.9, 1e-9, 2.51538751021963144e-300, -4.37872211267051603e297)] // Y(29.9, 1e-9) is too large
    [InlineData(1, 9e-7, 4.49999999999954417e-7, -707355.302634810456)]
    [InlineData(1, 0.99e-8, 4.95e-9, -64305027.5118769678)] // the method changes at 1e-8
    [InlineData(1, 1.01e-8, 5.05e-9, -63031660.6304536629)]
    public void JAndY_WhenXIsCloseToZero_KeepTheirDigits(double order, double x, double j, double y)
    {
        // from mpmath, as above
        Assert.Equal(1, BesselFunction.J(order, x) / j, 2e-14);
        Assert.Equal(1, BesselFunction.Y(order, x) / y, 2e-14);
    }

    [Fact]
    public void All_WhenTheArgumentsAreExtreme_AreNeverNaN()
    {
        double[] orders = [0, 1e-300, 0.3, 0.97, 1, 1.9, 40.5, 1e6];
        double[] sizes = [1e-300, 1e-150, 1e-20, 1, 1e5, 1e10, 1e20, 1e160, double.MaxValue];

        foreach (var order in orders)
        {
            foreach (var x in sizes)
            {
                Assert.False(double.IsNaN(BesselFunction.J(order, x)), $"J({order}, {x})");
                Assert.False(double.IsNaN(BesselFunction.Y(order, x)), $"Y({order}, {x})");
                Assert.False(double.IsNaN(BesselFunction.LogI(order, x)), $"LogI({order}, {x})");
                Assert.False(double.IsNaN(BesselFunction.LogK(order, x)), $"LogK({order}, {x})");
            }

            Assert.False(double.IsNaN(BesselFunction.J(order, double.Epsilon)), $"J({order}, epsilon)");
            Assert.False(double.IsNaN(BesselFunction.LogI(order, double.Epsilon)), $"LogI({order}, epsilon)");
        }
    }

    [Fact]
    public void All_WhenXIsZeroOrTheAnswerIsOutOfRange_ReturnTheLimit()
    {
        Assert.Equal(1, BesselFunction.J(0, 0));
        Assert.Equal(0, BesselFunction.J(1, 0));
        Assert.Equal(1, BesselFunction.I(0, 0));
        Assert.Equal(0, BesselFunction.I(0.5, 0));

        Assert.Equal(0, BesselFunction.J(1000, 1));
        Assert.Equal(double.NegativeInfinity, BesselFunction.Y(1000, 1));
        Assert.Equal(double.NegativeInfinity, BesselFunction.Y(1.9, 1e-300));
        Assert.Equal(double.PositiveInfinity, BesselFunction.I(0, 800));
        Assert.Equal(0, BesselFunction.K(0, 800));
    }

    [Fact]
    public void All_WhenAnArgumentIsOutOfRange_ThrowArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("order", () => BesselFunction.J(-1, 1));
        Assert.Throws<ArgumentOutOfRangeException>("order", () => BesselFunction.Y(double.NaN, 1));
        Assert.Throws<ArgumentOutOfRangeException>("order", () => BesselFunction.LogI(-0.5, 1));
        Assert.Throws<ArgumentOutOfRangeException>("order", () => BesselFunction.LogK(-0.5, 1));

        // each order takes a step, and 1e16 + 1 is still 1e16, so this would never end
        var error = Assert.Throws<ArgumentOutOfRangeException>("order", () => BesselFunction.J(1e16, 1e17));
        Assert.Contains("from 0 to 1,000,000", error.Message);

        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.J(0, -1));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.Y(0, 0));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.Y(0, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.LogK(0, double.PositiveInfinity));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.LogI(0, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.LogK(0, 0));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BesselFunction.LogK(0, 1e-301));
    }
}
