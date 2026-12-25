using Covary.Numerics.Algebra;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Algebra;

/// <summary>Root.Between and Root.Near with roots that were chosen first, and both sides of what they accept.</summary>
public class RootLimitsTests
{
    [Fact]
    public void Between_ForCurvesOfEveryShapeInAnyUnits_FindsTheirRoot()
    {
        // each crosses 0 at d = 0 only: straight, flat or vertical there, with a corner, or level further out
        (string Name, Func<double, double> F)[] shapes =
        [
            ("d", d => d), ("d^3", d => d * d * d), ("cbrt(d)", Math.Cbrt), ("d * |d|", d => d * Math.Abs(d)),
            ("a corner", d => d < 0 ? d : 100 * d), ("tanh(100d)", d => Math.Tanh(100 * d)), ("atan(d)", Math.Atan)
        ];

        foreach (var (name, f) in shapes)
            foreach (var root in new[] { 0, 1, -3, 1.0 / 3, 739_000.25 })
                foreach (var (width, height) in UnitPairs)
                {
                    var at = root * width;
                    var found = Root.Between(x => height * f((x - at) / width), at - 10 * width, at + 0.1 * width);

                    Assert.True(
                        Math.Abs(found - at) <= 1e-15 * Math.Abs(at) + 1e-100 * width,
                        $"{name} at {at:R}, units {width} and {height}: {found:R}");
                }
    }

    [Fact]
    public void Between_WhenFJumpsOverZero_AcceptsAThousandthOfItsLargestValue()
    {
        foreach (var root in new[] { 0, 1, -3 })
            foreach (var (width, height) in UnitPairs)
            {
                // from -height to height over the range, with a jump from -share to share of that at the root
                double Found(double share) => Root.Between(
                    x =>
                    {
                        var d = (x - root * width) / width;
                        return height * ((1 - share) * d + (d < 0 ? -share : share));
                    }, root * width - width, root * width + width);

                Assert.Equal(root * width, Found(0.99e-3), 1e-15 * Math.Abs(root * width) + 1e-100);
                Assert.Throws<CalculationException>(() => Found(1.01e-3));
            }
    }

    [Fact]
    public void Near_WhenEveryUnknownAndEquationHasItsOwnUnit_FindsTheRoot()
    {
        // e^(0.05 * s) = 1, where s adds up a_ij * (d + d^2 / 10) over the unknowns, and d is how far one is from its
        // root in its own unit. The 10s on the diagonal keep every other root far away
        var random = new Random(1);
        for (var trial = 0; trial < 100; trial++)
        {
            var n = 1 + trial % 4;
            double[] Row(Func<double> next) => [.. Enumerable.Range(0, n).Select(_ => next())];
            var (units, heights) = (Row(() => Units[random.Next(3)]), Row(() => Units[random.Next(3)]));
            var root = Row(() => random.Next(-10, 11) / 4.0); // about one in 20 is 0
            var a = Matrix<double>.Create(n, n, (i, j) => random.Next(-3, 4) + (i == j ? 10 : 0));

            var found = Root.Near(
                x => Vector<Dual>.Create(n, i =>
                {
                    Dual sum = 0;
                    for (var j = 0; j < n; j++)
                    {
                        var d = x[j] / units[j] - root[j];
                        sum += a[i, j] * (d + d * d / 10);
                    }

                    return heights[i] * (Dual.Exp(0.05 * sum) - 1);
                }),
                Row(() => random.NextDouble() - 0.5).Select((d, j) => units[j] * (root[j] + d)).ToArray());

            for (var j = 0; j < n; j++) Assert.Equal(root[j], found[j] / units[j], 1e-12);
        }
    }

    [Fact]
    public void Near_WhenACurveAlmostTouchesZero_TellsAGapFromRounding()
    {
        foreach (var (width, height) in UnitPairs)
            foreach (var start in new[] { 0.5, 3, -10 })
            {
                // (x - 1)^2 + gap has a root only if gap is 0. The terms of x^2 - 2x + 1 are about 1, and a gap of
                // 1e-13 of them can be rounding
                double Found(double gap) => Root.Near(
                    x => Vector<Dual>.From([height * (Dual.Pow(x[0] / width - 1, 2) + gap)]),
                    [start * width])[0] / width;

                Assert.Equal(1, Found(0), 1e-7);
                Assert.Throws<CalculationException>(() => Found(3e-13));

                // at 0 the unknown has no size of its own, and counts as a millionth of its start
                Assert.Throws<CalculationException>(() => Root.Near(
                    x => Vector<Dual>.From([height * (Dual.Pow(x[0] / width, 2) + 2e-23 * start * start)]),
                    [start * width]));
            }
    }

    [Fact]
    public void Near_WhenACurveAlmostTouchesZeroAtZero_MeasuresTheGapByTheStart()
    {
        // at x = 0 the terms of x^2 are 0, so x counts as a millionth of its start s, and the derivative is taken a
        // millionth of that away, at 0.885e-12 * s. So a gap of 1e-7 * 2 * 0.885e-12 * 1e-6 * s^2 is the largest that
        // can be rounding, which is 1.8e-25 * s^2
        foreach (var (width, height) in UnitPairs)
            foreach (var start in new[] { 0.5, 3, -10 })
            {
                double Found(double gap) => Root.Near(
                    x => Vector<Dual>.From([height * (Dual.Pow(x[0] / width, 2) + gap * start * start)]),
                    [start * width])[0] / width;

                Assert.Equal(0, Found(1e-25), 1e-12 * Math.Abs(start));
                Assert.Throws<CalculationException>(() => Found(3e-25));
            }
    }
}
