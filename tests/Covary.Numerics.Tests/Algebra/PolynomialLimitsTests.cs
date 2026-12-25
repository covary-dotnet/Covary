using Covary.Numerics.Algebra;

namespace Covary.Numerics.Tests.Algebra;

/// <summary>Both sides of what RealRoots and ComplexRoots accept, with roots that were chosen first.</summary>
public class PolynomialLimitsTests
{
    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void RealRoots_WhenOneIsRepeatedBesideOthers_FindsEach(double unit)
    {
        // near a double root the curve only touches the axis, and near a triple one it is flat. A triple root moves by
        // the cube root of the rounding, about 1e-5
        double[] plain = [-11, -3, 1, 2, 5, 7];
        foreach (var a in plain)
            foreach (var b in plain.Append(0).Where(b => b != a))
            {
                AssertRoots([a, b], unit, 1e-6, a, a, b);
                AssertRoots([a, b, 13], unit, 1e-6, a, a, b, 13);
                AssertRoots([a, b], unit, 1e-3, a, a, a, b);
            }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void RealRoots_WhenDegreeRises_AnswersUntilRoundingMovesARootByOnePercent(double unit)
    {
        // (x - 1)(x - 2)...(x - n)
        double[] Count(int n) => [.. Enumerable.Range(1, n).Select(k => (double)k)];

        for (var n = 3; n <= 15; n++) AssertRoots(Count(n), unit, 1e-4, Count(n));
        for (var n = 20; n <= 24; n++) Assert.Throws<CalculationException>(() => WithRoots(unit, Count(n)).RealRoots());

        // roots on both sides of 0 cancel less, and those that double each time do not disturb each other
        for (var n = 3; n <= 25; n++)
        {
            double[] around = [.. Count(n).Select(k => k - n / 2 - 1)];
            double[] powers = [.. Count(n).Select(k => Math.Pow(2, k - n / 2))];

            AssertRoots(around, unit, 1e-3, around);
            AssertRoots(powers, unit, 1e-9, powers);
        }
    }

    [Fact]
    public void RealRoots_WhenDegreeIsHigh_AgreesWithClosedForms()
    {
        for (var n = 20; n <= 60; n += 5)
        {
            // x^n = 2, and 1 + x + ... + x^n, which is (x^(n + 1) - 1) / (x - 1)
            var root = Math.Pow(2, 1.0 / n);
            var power = new Polynomial([-2, .. new double[n - 1], 1]).RealRoots();
            var sum = new Polynomial([.. Enumerable.Repeat(1.0, n + 1)]).RealRoots();

            Assert.Equal(n % 2 == 0 ? [-root, root] : [root], power.Select(x => Math.Round(x, 12)), Close);
            Assert.Equal(n % 2 == 0 ? [] : [-1], sum, Close);
        }

        static bool Close(double a, double b) => Math.Abs(a - b) < 1e-11;
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void RealRoots_WhenTwoAreAMillionthApart_FindsBothUntilRoundingHidesTheGap(double unit)
    {
        // halfway between them, (x - a)(x - b) is -gap^2 / 4, beside terms that add up to 4. Rounding hides 2.7e-15,
        // so a gap of 1e-7
        foreach (var a in new[] { 1, 7, -100 })
        {
            var apart = WithRoots(unit, a, a * (1 + 2e-7)).RealRoots();
            Assert.Equal(2, apart.Length);
            Assert.Equal(2e-7, Math.Abs(apart[1] - apart[0]) / Math.Abs(a * unit), 2e-8);

            var joined = Assert.Single(WithRoots(unit, a, a * (1 + 7e-8)).RealRoots());
            Assert.Equal(a * unit, joined, 1e-7 * Math.Abs(a * unit));
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ComplexRoots_WhenDegreeIsTwo_TellsARepeatedRootFromAPairBesideTheAxis(double unit)
    {
        // a repeated root stays real, although b^2 and 4ac round. A pair r +- 1e-7 * i * r is still told apart from it
        for (var i = 1; i <= 100; i++)
        {
            var r = i * 0.1 * unit;
            Assert.All(new Polynomial(r * r, -2 * r, 1).ComplexRoots(), root => Assert.Equal(0, root.Imaginary));

            var pair = new Polynomial(r * r * (1 + 1e-14), -2 * r, 1).ComplexRoots();
            Assert.Equal(-1e-7 * r, pair[0].Imaginary, 5e-9 * r);
            Assert.Equal(1e-7 * r, pair[1].Imaginary, 5e-9 * r);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ComplexRoots_WhenAPairIsAsCloseAsRoundingAllows_IsNotTakenForARepeatedRoot(double unit)
    {
        // b^2 and 4ac round by up to 3 epsilons together. For r^2 * (1 + 6 epsilon) they differ by 6 of them, so the
        // pair is r +- root(6 epsilon) * i * r. A last digit can make that 4.5 or 7.5, and never 3
        var epsilon = Math.BitIncrement(1) - 1;
        for (var i = 1; i <= 100; i++)
        {
            var r = i * 0.1 * unit;
            var pair = new Polynomial(r * r * (1 + 6 * epsilon), -2 * r, 1).ComplexRoots();

            Assert.InRange(pair[1].Imaginary / r, Math.Sqrt(3 * epsilon), Math.Sqrt(9 * epsilon));
            Assert.Equal(-pair[1].Imaginary, pair[0].Imaginary);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ComplexRoots_WhenOneMoreRootIsAdded_AnswersUntilRoundingCouldBeTheWholeRoot(double unit)
    {
        // the bound on what rounding can do to a root is n * 2n epsilons of the terms that cancel there, divided by the
        // distances to the others, and up to twice that. For 10, 11, ..., 22 it is 0.4 of a root, and with 23 it is 3
        double[] roots = [.. Enumerable.Range(10, 13).Select(k => k * unit)];

        var found = WithRoots(1, roots).ComplexRoots();

        Assert.Equal(roots.Length, found.Length);
        Assert.All(roots.Zip(found), pair =>
            Assert.InRange((pair.Second - pair.First).Magnitude, 0, 0.01 * pair.First));
        Assert.Throws<CalculationException>(() => WithRoots(1, [.. roots, 23 * unit]).ComplexRoots());
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ComplexRoots_WhenARootIsRepeated_AnswersUntilNoDigitIsLeft(double unit)
    {
        // rounding moves the roots of (x - r)^m by its m-th root, so 4 equal roots keep 4 digits, 6 keep 2 or 3, and 11
        // about 1, which is too close to none to be sure
        for (var r = 0.5; r <= 10; r += 0.5)
        {
            foreach (var (times, tolerance) in new[] { (4, 1e-3), (5, 4e-3), (6, 0.01) })
            {
                var found = WithRoots(unit, [.. Enumerable.Repeat(r, times)]).ComplexRoots();
                Assert.Equal(times, found.Length);
                Assert.All(found, root => Assert.InRange((root - r * unit).Magnitude, 0, tolerance * r * unit));
            }

            Assert.Throws<CalculationException>(() => WithRoots(unit, [.. Enumerable.Repeat(r, 11)]).ComplexRoots());
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void ComplexRoots_WhenARootIsRepeatedBesideTwoOthers_KeepsTheDigitsThatRoundingLeaves(double unit)
    {
        // rounding hides 2 * (n + 1) epsilons of the terms, and beside a root that occurs m times the curve has a
        // height of |x - root|^m * the distances to the others. A double root and a triple one with every two others
        double[] plain = [.. Enumerable.Range(-6, 13).Where(k => k != 0)];
        foreach (var times in new[] { 2, 3 })
            foreach (var a in plain)
                foreach (var b in plain.Where(b => b != a))
                    foreach (var c in plain.Where(c => c > b && c != a))
                    {
                        var p = WithRoots(1, [.. Enumerable.Repeat(a, times), b, c]);
                        var terms = p.Coefficients.ToArray().Select((k, i) => Math.Abs(k * Math.Pow(a, i))).Sum();
                        var hidden = 2 * (p.Degree + 1) * Rounding.MachineEpsilon<double>() * terms;
                        var room = Math.Pow(hidden / Math.Abs((a - b) * (a - c)), 1.0 / times);

                        var found = WithRoots(unit, [.. Enumerable.Repeat(a, times), b, c]).ComplexRoots()
                            .Select(root => (root / unit - a).Magnitude).Order().ToArray();

                        Assert.InRange(found[times - 1], 0, room);
                    }
    }

    /// <summary>Checks the roots of the polynomial with these factors, relative to each root.</summary>
    private static void AssertRoots(double[] expected, double unit, double tolerance, params double[] factors)
    {
        var found = WithRoots(unit, factors).RealRoots();

        Assert.Equal(expected.Length, found.Length);
        Assert.All(expected.Order().Zip(found), pair =>
            Assert.Equal(pair.First * unit, pair.Second, tolerance * Math.Abs(pair.First * unit)));
    }

    /// <summary>(x - r)(x - s)... for each root times the unit.</summary>
    private static Polynomial WithRoots(double unit, params double[] roots) =>
        roots.Aggregate(new Polynomial(1), (product, root) => product * new Polynomial(-root * unit, 1));
}
