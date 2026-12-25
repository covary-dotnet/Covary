using Covary.Numerics.Algebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Algebra;

/// <summary>
/// Bisection has no rounding of its own, so there is no tolerance here: it ends at the change of sign, to the last
/// digit.
/// </summary>
public class RootRules
{
    // each rises through 0 at 0. The cube root is vertical there, the cube is flat, and the last two level off
    private static readonly Func<double, double>[] Shapes =
        [t => t, Math.Cbrt, t => t * t * t, Math.Atan, t => t / (1 + Math.Abs(t))];

    /// <summary>A place that is often 0, or large beside the range. Two of them can be 1e-9 apart.</summary>
    private static Generator<double> Place { get; } = Generate.Frequency(
        (1, HardNumbers.Offset),
        (2, Generate.Build(
            Generate.Between(-70, 70),
            Generate.Frequency((1, Generate.Constant(0)), (1, Generate.Between(-9, 9))),
            (sevenths, billionths) => sevenths / 7.0 + billionths * 1e-9)));

    /// <summary>-Below just left of the place, and Above from the place on. If both are 0, there is no jump.</summary>
    private sealed record Jump(double Below, double Above)
    {
        private static Generator<double> Side { get; } = Generate.Frequency(
            (1, Generate.Constant(0.0)), (2, HardNumbers.Positive(-7, 1)));

        public static Generator<Jump> Draw { get; } =
            Generate.Build(Side, Side, (below, above) => new Jump(below, above));
    }

    /// <summary>How far the range goes to each side of the place, and which end comes first.</summary>
    private sealed record Range(double Left, double Right, bool Backwards)
    {
        public static Generator<Range> Draw { get; } = Generate.Build(
            HardNumbers.Positive(-3, 6),
            HardNumbers.Positive(-3, 6),
            Generate.Boolean(),
            (left, right, backwards) => new Range(left, right, backwards));

        public double Between(Func<double, double> f, double lowest, double highest) => Backwards
            ? Root.Between(f, highest + Right, lowest - Left)
            : Root.Between(f, lowest - Left, highest + Right);
    }

    [Fact]
    public void Between_WhenFCrossesOnce_EndsThereAndRefusesAJump() =>
        Property.ForAll(
            Generate.Tuple(Place, Generate.Between(0, Shapes.Length - 1), HardNumbers.Unit),
            Jump.Draw,
            Range.Draw,
            (curve, jump, range) =>
            {
                var (place, shape, unit) = curve;
                double F(double x) => unit * (x < place
                    ? Shapes[shape](x - place) - jump.Below
                    : Shapes[shape](x - place) + jump.Above);

                // f only rises, so it is furthest from 0 at an end, and closest beside the place
                var largest = Math.Max(-F(place - range.Left), F(place + range.Right));
                var (before, after) = (-F(Math.BitDecrement(place)), F(place));
                var share = Math.Max(before, after) / largest;
                Property.Assume(Math.Abs(share - 1e-3) > 1e-12); // the limit, where rounding could decide
                var isRoot = before == 0 || after == 0;
                var isJump = !isRoot && share > 1e-3;
                Property.Cover(isJump, 20, "a jump");
                Property.Cover(!isJump && !isRoot && jump.Above > 0, 10, "a jump that is small enough");
                Property.Cover(isRoot, 20, "a root");

                if (isJump)
                {
                    Assert.Throws<CalculationException>(() => range.Between(F, place, place));
                    return;
                }

                var x = range.Between(F, place, place);

                // both sides of a small jump are as good as a root, and it is the one closer to 0
                if (x != Math.BitDecrement(place)) AssertIsRoot(place, x);
                Assert.Equal(Math.Min(before, after), Math.Abs(F(x)));
            }).CheckOn(300);

    [Fact]
    public void Between_WhenFCrossesSeveralTimes_EndsAtOneOfTheRoots() =>
        Property.ForAll(
            Generate.Tuple(Place, Generate.Between(0, Shapes.Length - 1)).Array(1, 7),
            HardNumbers.Unit,
            Range.Draw,
            (factors, unit, range) =>
            {
                // the same root twice does not cross, and with an even number f has the same sign at both ends
                factors = [.. factors.DistinctBy(factor => factor.Item1)];
                if (factors.Length % 2 == 0) factors = factors[1..];
                var roots = factors.Select(factor => factor.Item1).ToArray();
                Property.Cover(roots.Length > 1, 30, "several roots");
                double F(double x) => factors.Aggregate(unit, (product, factor) =>
                    product * Shapes[factor.Item2](x - factor.Item1));

                var x = range.Between(F, roots.Min(), roots.Max());

                AssertIsRoot(roots.MinBy(root => Math.Abs(x - root)), x);
            }).CheckOn(300);

    // the difference of two doubles is only 0 if they are equal, so f is 0 at the root alone. But very close to
    // the root 0, a cube or a product can be too small for a double
    private static void AssertIsRoot(double root, double x) =>
        Assert.True(x == root || root == 0 && Math.Abs(x) < 1e-40, $"{x:R} is not the root {root:R}");
}
