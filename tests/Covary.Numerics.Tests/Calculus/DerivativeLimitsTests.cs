using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>Derivative.At along rows of functions with a known slope, and both sides of what it accepts.</summary>
public class DerivativeLimitsTests
{
    private static readonly double[] Units = [1e-6, 1, 1e6];

    private static readonly (double Width, double Height)[] UnitPairs =
        [.. Units.SelectMany(width => Units.Select(height => (width, height)))];

    // each with its derivative, at points where it bends gently over a step of 1
    private static readonly (string Name, Func<double, double> F, Func<double, double> Slope)[] Curves =
    [
        ("sin(x)", Math.Sin, Math.Cos),
        ("e^x", Math.Exp, Math.Exp),
        ("x^2", x => x * x, x => 2 * x),
        ("(x - 1)^2", x => (x - 1) * (x - 1), x => 2 * (x - 1)),
        ("x^3 - x", x => x * x * x - x, x => 3 * x * x - 1),
        ("e^(-x^2 / 2)", x => Math.Exp(-x * x / 2), x => -x * Math.Exp(-x * x / 2)),
        ("1 / (1 + e^-x)", x => 1 / (1 + Math.Exp(-x)), x => 1 / (2 + Math.Exp(x) + Math.Exp(-x))),
        ("x * sin(x)", x => x * Math.Sin(x), x => Math.Sin(x) + x * Math.Cos(x)),
        ("3x + 2", x => 3 * x + 2, _ => 3)
    ];

    [Fact]
    public void At_ForPlainCurvesInAnyUnits_FindsEverySlope()
    {
        // 0, 1 and 1% beside it hold flat points and slopes that are almost 0. None of these may be refused
        double[] places = [-3, -1, 0, 0.5, 1, 1.01, 2];

        foreach (var (name, f, slope) in Curves)
            foreach (var x in places)
                foreach (var (width, height) in UnitPairs)
                    foreach (var constant in new[] { 0, 1, 1000 })
                    {
                        var found = Derivative.At(
                            u => height * (constant + f(u / width)), x * width, largestStep: width);

                        // the constant rounds by 1e-13 at most, and a step of 1/8 or less makes about 100 times that
                        var error = Math.Abs(found * width / height - slope(x));
                        Assert.True(
                            error <= 1e-7 * Math.Abs(slope(x)) + 1e-14 * (100 * constant + 1000),
                            $"{name} + {constant} at {x:R}, units {width} and {height}: off by {error:R}");
                    }
    }

    [Theory]
    [InlineData(1e-6, 1e-6)]
    [InlineData(1e-7, 1e-5)]
    [InlineData(1e-8, 1e-5)]
    public void At_WhenAConstantIsFarLargerThanTheCurve_KeepsTheDigitsOfTheRemarks(double share, double tolerance)
    {
        // the constant makes the slope this share of f(x) / largestStep
        foreach (var (name, f, slope) in Curves)
            for (var x = -2.0; x <= 2; x += 0.125)
            {
                if (Math.Abs(slope(x)) < 0.05) continue;
                var constant = Math.Abs(slope(x)) / share;

                var found = Derivative.At(u => constant + f(u), x, largestStep: 1);

                Assert.True(
                    Math.Abs(found / slope(x) - 1) <= tolerance,
                    $"{name} + {constant:R} at {x}: {found:R}, not {slope(x):R}");
            }
    }

    [Fact]
    public void At_WhenThereIsNoDerivative_ThrowsInAnyUnits()
    {
        // corners, jumps on either side of x, and curves that are vertical at x. A slope beside them must not hide it
        Func<double, double>[] shapes =
        [
            Math.Abs,
            d => Math.Max(0, d),
            d => d < 0 ? 0 : 1,
            d => d <= 0 ? 0 : 1,
            Math.Cbrt,
            d => Math.Sqrt(Math.Abs(d))
        ];

        foreach (var shape in shapes)
            foreach (var x in new[] { 0, 1, -3, 1000.0 / 3 })
                foreach (var (width, height) in UnitPairs)
                    foreach (var slope in new[] { 0, 1, 100 })
                        foreach (var constant in new[] { 0, 1e4 })
                        {
                            Assert.Throws<CalculationException>(() => Derivative.At(
                                u => height * (constant + slope * (u / width) + shape((u - x * width) / width)),
                                x * width,
                                width));
                        }
    }

    [Fact]
    public void At_WhenACornerIsTiny_IgnoresItBelowTheAccuracyOnly()
    {
        foreach (var (width, height) in UnitPairs)
        {
            // the slopes on the two sides are 2 * bend apart, and may differ by 1e-7 of the steeper one
            double Found(double bend) =>
                Derivative.At(u => height * (u / width + bend * Math.Abs(u / width)), 0, largestStep: width);

            Assert.Equal(1, Found(4e-8) * width / height, 1e-7);
            Assert.Throws<CalculationException>(() => Found(6e-8));
        }
    }

    [Fact]
    public void At_WhenRoundingLeavesFourDigits_AnswersInAnyUnits()
    {
        foreach (var (width, height) in UnitPairs)
        {
            // for a step of 1/8 rounding can move this slope by 80 epsilons = 1.8e-14, which is 1e-4 of 1.8e-10
            double Found(double slope) =>
                Derivative.At(u => height * (1 + slope * (u / width)), 0, largestStep: width) * width / height;

            Assert.Equal(1.9e-10, Found(1.9e-10), 1.8e-14);
            Assert.Throws<CalculationException>(() => Found(1.7e-10));
        }
    }

    [Fact]
    public void HessianAt_WhenAnEntryShouldBeZero_IgnoresACornerBelowItsAccuracyOnly()
    {
        foreach (var unit in Units)
        {
            // f = (x^2 + y^2) / 2 + bend * |x| * y, where y has a unit of its own. The diagonal is 1 and 1 / unit^2
            // the derivative along y has a corner in x, with the slopes -bend and bend. They may be 1e-10 apart
            double Entry(double bend) => Hessian.At(
                v => (v[0] * v[0] + v[1] / unit * (v[1] / unit)) / 2 + bend * Dual.Abs(v[0]) * (v[1] / unit),
                [0, 0],
                largestStep: 1)[1, 0] * unit;

            Assert.Equal(0, Entry(4e-11), 1e-10);
            Assert.Throws<CalculationException>(() => Entry(6e-11));
        }
    }
}
