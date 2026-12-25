using System.Globalization;
using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Algebra;

public class RootNearTests
{
    [Fact]
    public void Near_WhenLinesCross_FindsTheirPoint()
    {
        // 2x + y = 5 and x + 3y = 10 meet at (1, 3)
        AssertClose([1, 3], Root.Near(p => Equations(2 * p[0] + p[1] - 5, p[0] + 3 * p[1] - 10), Start(0, 0)), 1e-15);
    }

    [Fact]
    public void Near_WhenACircleMeetsACurve_FindsTheRootThatTheStartLeadsTo()
    {
        // x^2 + y^2 = 4 and y = e^x meet twice. Expected values are from Python's mpmath, worked out to 40 digits
        AssertClose([0.639263074808418896, 1.89508382959342615], Root.Near(CircleAndExp, Start(1, 1)), 1e-15);
        AssertClose([-1.99537317006319602, 0.135962907412101936], Root.Near(CircleAndExp, Start(-2, 0)), 1e-15);
    }

    [Fact]
    public void Near_WhenWholeStepsOvershoot_ShortensThem()
    {
        // from 3, whole Newton steps for atan(x) jump to -9.5, then 124, and further away each time
        static Dual Atan(Dual x) => new(Math.Atan(x.Value), x.Derivative / (1 + x.Value * x.Value));

        AssertClose([0], Root.Near(p => Equations(Atan(p[0])), Start(3)), 1e-15);
    }

    [Fact]
    public void Near_WhenEquationsAreBadlyScaled_AgreesWithReferenceValues()
    {
        // Powell's badly scaled function, from More, Garbow and Hillstrom (1981). Its unknowns differ by 1e6 times
        // expected values are from Python's mpmath, worked out to 40 digits
        var root = Root.Near(
            p => Equations(1e4 * p[0] * p[1] - 1, Dual.Exp(-p[0]) + Dual.Exp(-p[1]) - 1.0001), Start(0, 1));

        Assert.Equal(1, root[0] / 1.09815932969980536e-5, 1e-12);
        Assert.Equal(1, root[1] / 9.10614673986662434, 1e-12);
    }

    [Theory]
    [InlineData(1e-100, 1e100, 1, 1)]
    [InlineData(1, 1, 1e100, 1e-100)]
    [InlineData(1e8, 1e-12, 1e15, 1e-9)]
    public void Near_WhenUnitsChange_FindsTheSameRoot(double unitOfX, double unitOfY, double first, double second)
    {
        var root = Root.Near(p =>
        {
            var values = CircleAndExp(Equations(p[0] / unitOfX, p[1] / unitOfY));
            return Equations(first * values[0], second * values[1]);
        }, Start(10 * unitOfX, 10 * unitOfY));

        AssertClose([0.639263074808418896, 1.89508382959342615],
            Vector<double>.From([root[0] / unitOfX, root[1] / unitOfY]), 1e-14);
    }

    [Fact]
    public void Near_WhenThereAreManyUnknowns_SolvesEveryEquation()
    {
        // Broyden's tridiagonal function, from the same paper: (3 - 2x_i) * x_i - x_{i-1} - 2x_{i+1} + 1 = 0
        static Vector<Dual> F(Vector<Dual> x) => Vector<Dual>.Create(x.Length, i =>
            (3 - 2 * x[i]) * x[i] - (i > 0 ? x[i - 1] : 0) - 2 * (i + 1 < x.Length ? x[i + 1] : 0) + 1);

        var root = Root.Near(F, Vector<double>.Create(100, _ => -1));

        var left = F(Vector<Dual>.Create(100, i => root[i]));
        Assert.All(left.AsSpan().ToArray(), value => Assert.Equal(0, value.Value, 1e-14));
    }

    [Fact]
    public void Near_ForManyRandomEquations_IsAtARootOrThrows()
    {
        // A * x + x^2 = b in three unknowns, with x^2 entry by entry, and b chosen so that there is a root
        // the starts are far away, and 41 of them lead to a point where no step helps. That is not decided by rounding:
        // it stays 41 if each start and each b move by up to 1e-12 of their size
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 100; trial++)
        {
            var a = Matrix<Dual>.Create(3, 3, (_, _) => 4 * random.NextDouble() - 2);
            var known = Vector<Dual>.Create(3, _ => 4 * random.NextDouble() - 2);
            var b = a * known + known.PointwiseMultiply(known);
            Vector<Dual> F(Vector<Dual> x) => a * x + x.PointwiseMultiply(x) - b;

            try
            {
                var root = Root.Near(F, Vector<double>.Create(3, _ => 4 * random.NextDouble() - 2));
                var left = F(Vector<Dual>.Create(3, i => root[i]));

                Assert.All(left.AsSpan().ToArray(), value => Assert.Equal(0, value.Value, 1e-13));
            }
            catch (CalculationException)
            {
                refused++;
            }
        }

        Assert.Equal(41, refused);
    }

    [Fact]
    public void Near_WhenRoundingInFStopsTheSteps_StillFindsTheRoot()
    {
        // the trigonometric function from the same paper. Its cosines are near 1, so they round by far more than x does
        // expected values are from Python's mpmath, worked out to 40 digits
        static Vector<Dual> F(Vector<Dual> x)
        {
            Dual sum = 0;
            foreach (var value in x.AsSpan()) sum += Dual.Cos(value);
            return Vector<Dual>.Create(
                x.Length, i => x.Length - sum + (i + 1) * (1 - Dual.Cos(x[i])) - Dual.Sin(x[i]));
        }

        AssertClose(
            [0.138658662089595255, 0.152381230481523286, 0.467787232475188922],
            Root.Near(F, Start(0.25, 0.25, 0.25)), 1e-14);
    }

    [Fact]
    public void Near_WhenAStepIsUncertain_StillTakesIt()
    {
        // x_0 = 1 and x_t = 2 * x_{t-1} - 1, so every x is 1. An error at the start is 2^59 times larger at the end, so
        // Lu.Solve refuses to give the step. But the search can see that the step leads to a root, and here it is exact
        var x = Root.Near(
            v => Vector<Dual>.Create(60, t => t == 0 ? v[0] - 1 : v[t] - 2 * v[t - 1] + 1),
            Vector<double>.Create(60, _ => 2));

        Assert.All(x.AsSpan().ToArray(), value => Assert.Equal(1, value));
    }

    [Fact]
    public void Near_WhenCurvesOnlyTouch_FindsHalfOfTheDigits()
    {
        // the line x + y = 2 is a tangent of the circle x^2 + y^2 = 2 at (1, 1), so the Jacobian is singular there
        AssertClose([1, 1], Root.Near(p => CircleAndLine(p, sum: 2), Start(3, 0.5)), 1e-7);
    }

    [Fact]
    public void Near_ForManyTangentsOfACircle_FindsWhereTheyTouch()
    {
        // cos(angle) * x + sin(angle) * y = 2 touches the circle of radius 2 at (2 * cos(angle), 2 * sin(angle))
        // the Jacobian at the end is almost singular, and its slopes are only clear a short way off
        var random = new Random(1);
        for (var i = 0; i < 2000; i++)
        {
            var (sin, cos) = Math.SinCos(2 * Math.PI * random.NextDouble());

            var root = Root.Near(
                p => Equations(p[0] * p[0] + p[1] * p[1] - 4, cos * p[0] + sin * p[1] - 2), Start(-5, 2));

            AssertClose([2 * cos, 2 * sin], root, 1e-6);
        }
    }

    [Fact]
    public void Near_WhenCurvesTouchAtZero_ComesVeryClose()
    {
        // for x^2 each step only halves x, so it never gets to 0
        AssertClose([0], Root.Near(p => Equations(p[0] * p[0]), Start(1)), 1e-29);
        AssertClose([0, 0], Root.Near(p => Equations(p[0] * p[0] + p[1] * p[1], p[0] - p[1]), Start(1, 2)), 1e-29);
    }

    [Fact]
    public void Near_WhenRoundingHidesARootAtZero_StillFindsIt()
    {
        // the circle goes through (0, 0), but 0.01 + 0.49 - 0.5 is not exactly 0 in doubles
        var root = Root.Near(
            p => Equations(Dual.Pow(p[0] - 0.1, 2) + Dual.Pow(p[1] - 0.7, 2) - 0.5, p[0] - p[1]), Start(-1, -0.5));

        AssertClose([0, 0], root, 1e-15);
    }

    [Fact]
    public void Near_WhenRoundingHidesARootFromAStartAtZero_SaysSo()
    {
        // 0.6 + 0.3 - 0.9 is 0, but -1e-16 in doubles, and nothing is small beside an x that starts and ends at 0
        static Vector<Dual> F(Vector<Dual> p) => Equations(p[0] + 0.6 + 0.3 - 0.9);

        var error = Assert.Throws<CalculationException>(() => Root.Near(F, Start(0)));

        Assert.Contains("The steps end at [0], which is not a root, or is one that rounding hides", error.Message);
        AssertClose([0], Root.Near(F, Start(1)), 1e-15);

        // one unknown that starts at 0 is enough
        var system = Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(F(p)[0], p[1] - 2), Start(0, 3)));
        Assert.Contains("or is one that rounding hides", system.Message);

        // with 1e-6 * x, a start of 1 is still too close to 0
        static Vector<Dual> Slow(Vector<Dual> p) => Equations(1e-6 * p[0] + 0.6 + 0.3 - 0.9);
        Assert.Throws<CalculationException>(() => Root.Near(Slow, Start(1)));
        AssertClose([0], Root.Near(Slow, Start(1e6)), 1e-9);
    }

    [Theory]
    [InlineData("0.000001", 47)]
    [InlineData("1", 54)]
    [InlineData("1000000", 38)]
    public void Near_ForManySumsThatCancel_FindsEveryRootFromAStartOfTheirSize(string unit, int refusedFromZero)
    {
        // as text, because .NET 11 keeps every digit of the double 1e-6 in a decimal, and .NET 10 only 15
        var exact = decimal.Parse(unit, CultureInfo.InvariantCulture);
        var size = (double)exact;

        // a + b + x - c - d is 0 at x = 0, because d is worked out exactly, as a decimal
        var random = new Random(1);
        decimal Amount() => random.Next(1, 10_000_000) / 10_000_000m * exact;

        var refused = 0;
        for (var trial = 0; trial < 100; trial++)
        {
            var (a, b, c) = (Amount(), Amount(), Amount());
            var d = a + b - c;
            Vector<Dual> F(Vector<Dual> p) => Equations((double)a + (double)b + p[0] - (double)c - (double)d);

            Assert.Equal(0, Root.Near(F, Start(size))[0] / size, 1e-15);
            Assert.Equal(0, Root.Near(F, Start(-size / 100))[0] / size, 1e-15);

            if (Record.Exception(() => Root.Near(F, Start(0))) is CalculationException) refused++;
        }

        Assert.Equal(refusedFromZero, refused);
    }

    [Theory]
    [InlineData(0, 24)]
    [InlineData(0.1, 1)]
    public void Near_ForManyCirclesThroughZero_FindsMoreRootsFromAStartBesideIt(double start, int refusals)
    {
        // the line y = x crosses a circle around (a, b) at (0, 0), if a^2 + b^2 is the square of its radius
        var random = new Random(1);
        var refused = 0;
        for (var trial = 0; trial < 100; trial++)
        {
            var (a, b) = (random.Next(1, 30), random.Next(1, 30));
            Vector<Dual> F(Vector<Dual> p)
            {
                var (x, y) = (p[0] - a / 10.0, p[1] - b / 10.0);
                return Equations(x * x + y * y - (a * a + b * b) / 100.0, p[0] - p[1]);
            }

            var error = Record.Exception(() => AssertClose([0, 0], Root.Near(F, Start(start, start)), 1e-14));

            if (error is CalculationException) refused++;
            else Assert.Null(error);
        }

        Assert.Equal(refusals, refused);
    }

    [Theory]
    [InlineData(1e-20)]
    [InlineData(1e-12)]
    [InlineData(1)]
    public void Near_WhenItStartsAtZeroAndThereIsNoRoot_ThrowsCalculationException(double unit)
    {
        // the parabola is 1e-9 above 0 at its lowest point, and tan is infinite where it starts
        Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(Dual.Pow(p[0] / unit - 1, 2) + 1e-9), Start(0)));
        Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(Dual.Tan(p[0] / unit + Math.PI / 2)), Start(0)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(60_000)]
    public void Near_WhenFunctionJumpsOverZero_ThrowsCalculationException(double start)
    {
        // a bonus of 100 is paid from sales of 50,000 on, so the total goes from 40,000 to 40,100 and is never 40,050
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(0.8 * p[0] + (p[0].Value >= 50_000 ? 100 : 0) - 40_050), Start(start)));
    }

    [Fact]
    public void Near_ForManyLinesThatJumpOverZero_ThrowsCalculationException()
    {
        // m * (x - at) goes from below 0 to above 0 at x = at, but never through it. Half of the jumps are at 0
        var random = new Random(1);
        for (var trial = 0; trial < 20; trial++)
        {
            var at = trial % 2 == 0 ? 0 : 20 * random.NextDouble() - 10;
            var (m, below, above) = (10 * random.NextDouble(), -random.NextDouble() - 0.01, random.NextDouble() + 0.01);

            foreach (var start in new[] { 0, 1, at })
                Assert.Throws<CalculationException>(() => Root.Near(
                    p => Equations(m * (p[0] - at) + (p[0].Value >= at ? above : below)), Start(start)));
        }
    }

    [Fact]
    public void Near_WhenRoundingIsLargerThanTheRoot_ThrowsCalculationException()
    {
        // x + 1e18 only changes when x moves by more than 64, so from 1 there is no way to 5
        Assert.Throws<CalculationException>(() => Root.Near(p => Equations(p[0] + 1e18 - 1e18 - 5), Start(1)));
    }

    [Theory]
    [InlineData(0.217)]
    [InlineData(0.732)]
    public void Near_WhenFunctionLevelsOffAboveZero_ThrowsCalculationException(double above)
    {
        // e^-x is so flat from about 720 that the next step is infinite
        Assert.Throws<CalculationException>(() => Root.Near(p => Equations(Dual.Exp(-p[0]) + above), Start(0)));
    }

    [Fact]
    public void Near_WhenItStartsInACorner_DoesNotMistakeItForARoot()
    {
        static Dual Size(Dual x) => x.Value < 0 ? -x : x;

        // |x| + 1 turns back at 0, and is never below 1. With - x^2 / 50 it has roots, but near 51 and -51
        Assert.Throws<CalculationException>(() => Root.Near(p => Equations(Size(p[0]) + 1), Start(0)));
        Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(Size(p[0]) + 1 - p[0] * p[0] / 50), Start(0)));
    }

    [Fact]
    public void Near_WhenOneOfTwoEquationsHasNoRoot_ThrowsCalculationException()
    {
        // on the line x + y = 0 the second equation jumps from -1 to 1 where x + 1.01y is 0
        Assert.Throws<CalculationException>(() => Root.Near(p =>
        {
            var line = p[0] + 1.01 * p[1];
            return Equations(p[0] + p[1], line + (line.Value >= 0 ? 1 : -1));
        }, Start(0, 0)));

        // a power of e is above 0, and so never -0.5
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(Dual.Exp(5 * p[1] - p[0]) + 0.5, p[0] - 2 * p[1] - 1), Start(0, 0)));
    }

    [Fact]
    public void Near_WhenOneUnknownIsMuchSmaller_KeepsItsRoot()
    {
        // y^2 = y has the roots 0 and 1, and the start is exactly at the second
        AssertClose([1e10, 1], Root.Near(p => Equations(p[0] - 1e10, p[1] * p[1] - p[1]), Start(1e10, 1)), 0);
    }

    [Fact]
    public void Near_WhenCurvesJustMiss_ThrowsCalculationException()
    {
        // moved out by 1e-9, the same line no longer meets the circle, and the parabola is 1e-9 above 0
        Assert.Throws<CalculationException>(() => Root.Near(p => CircleAndLine(p, sum: 2 + 1e-9), Start(3, 0.5)));
        Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(Dual.Pow(p[0] - 1, 2) + 1e-9), Start(3)));
    }

    [Fact]
    public void Near_WhenThereIsNoRoot_SaysWhereItStopped()
    {
        // the lowest point of x^2 + 1 is 1, and 1 / x gets closer to 0 for ever
        var stuck = Assert.Throws<CalculationException>(() => Root.Near(p => Equations(p[0] * p[0] + 1), Start(3)));
        Assert.Contains("The steps end at [", stuck.Message);

        var endless = Assert.Throws<CalculationException>(() => Root.Near(p => Equations(1 / p[0]), Start(1)));
        Assert.Contains("The steps end at [1.26765E+30], which is not a root. There", endless.Message);
    }

    [Fact]
    public void Near_WhenEquationsAreDependent_SaysThatTheJacobianIsSingular()
    {
        // x + y = 1 and 2x + 2y = 2 are the same line, so every point of it is a root
        var error = Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(p[0] + p[1] - 1, 2 * p[0] + 2 * p[1] - 2), Start(0, 0)));

        Assert.Contains("singular at [0, 0]", error.Message);
        Assert.IsType<CalculationException>(error.InnerException);
    }

    [Fact]
    public void Near_WhenStartIsAPole_DoesNotMistakeItForARoot()
    {
        // tan(x) = x has roots at 0 and 4.4934..., and tan(x) is infinite at pi / 2
        static Vector<Dual> F(Vector<Dual> p) => Equations(Dual.Tan(p[0]) - p[0]);

        Assert.Throws<CalculationException>(() => Root.Near(F, Start(Math.PI / 2)));

        // the expected value is from Python's mpmath, worked out to 40 digits
        AssertClose([4.49340945790906418], Root.Near(F, Start(4.4)), 1e-15);

        // y = tan(x) meets a circle, but not at pi / 2. The steps can solve the circle without leaving the pole
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(Dual.Tan(p[0]) - p[1], p[0] * p[0] + p[1] * p[1] - 10), Start(Math.PI / 2, 1)));

        // here x and y can move together without leaving the pole
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(Dual.Tan(p[0] - p[1] + Math.PI / 2), p[0] + p[1] - 2), Start(1, 1)));
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(Dual.Tan(p[0] - p[1] - 1 + Math.PI / 2), p[0] + p[1] - 3), Start(2, 1)));
        Assert.Throws<CalculationException>(() => Root.Near(
            p => Equations(Dual.Tan(p[0] + p[1] - p[2] - 1 + Math.PI / 2), p[0] - p[1], p[1] - 1), Start(1, 1, 1)));
    }

    [Fact]
    public void Near_WhenFHasNoValueOnTheWay_TakesAShorterStep()
    {
        // from 5, the whole step for log(x) = 0 goes to 5 - 5 * log(5) = -3
        AssertClose([1], Root.Near(p => Equations(Dual.Log(p[0])), Start(5)), 1e-15);
    }

    [Fact]
    public void Near_WhenFIsNotFinite_SaysWhere()
    {
        var value = Assert.Throws<CalculationException>(
            () => Root.Near(p => Equations(p[0], Dual.Log(p[1])), Start(1, -1)));
        Assert.Contains("f or its derivatives are not finite at [1, -1]", value.Message);

        // root(x) is 0 at 0, but infinitely steep
        var slope = Assert.Throws<CalculationException>(() => Root.Near(p => Equations(Dual.Sqrt(p[0]) - 1), Start(0)));
        Assert.Contains("f or its derivatives are not finite at [0]", slope.Message);
    }

    [Fact]
    public void Near_WhenStartIsARoot_ReturnsACopy()
    {
        var initial = Start(2);

        var root = Root.Near(p => Equations(p[0] * p[0] - 4), initial);
        initial[0] = 7;

        Assert.Equal(2, root[0]);

        // x^2 is flat at its root, so there is no step from there, and none is needed
        Assert.Equal(0, Root.Near(p => Equations(p[0] * p[0]), Start(0))[0]);
    }

    [Fact]
    public void Near_WhenFunctionReusesItsVectors_IsNotAffected()
    {
        var values = new Vector<Dual>(2);

        var root = Root.Near(p =>
        {
            CircleAndExp(p).AsSpan().CopyTo(values.AsWritableSpan());
            p[0] = 100;
            return values;
        }, Start(1, 1));

        AssertClose([0.639263074808418896, 1.89508382959342615], root, 1e-15);
    }

    [Fact]
    public void Near_WhenAnArgumentIsWrong_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentNullException>("f", () => Root.Near(null!, Start(1)));
        Assert.Throws<ArgumentException>("initial", () => Root.Near(p => p, Start()));
        Assert.Throws<ArgumentException>("initial", () => Root.Near(p => p, Start(1, double.NaN)));
        Assert.Throws<ArgumentException>("f", () => Root.Near(p => Equations(p[0] + p[1]), Start(1, 2)));
        Assert.Throws<ArgumentException>("f", () => Root.Near(p => Equations(p[0], p[0] - 1), Start(1)));
    }

    private static Vector<double> Start(params double[] values) => Vector<double>.From(values);

    private static Vector<Dual> Equations(params Dual[] values) => Vector<Dual>.From(values);

    private static Vector<Dual> CircleAndExp(Vector<Dual> p) =>
        Equations(p[0] * p[0] + p[1] * p[1] - 4, p[1] - Dual.Exp(p[0]));

    private static Vector<Dual> CircleAndLine(Vector<Dual> p, double sum) =>
        Equations(p[0] * p[0] + p[1] * p[1] - 2, p[0] + p[1] - sum);
}
