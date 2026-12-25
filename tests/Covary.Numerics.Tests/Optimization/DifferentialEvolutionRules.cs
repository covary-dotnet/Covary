using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>Bowls with a lowest point that is chosen first: on a limit, close to one, or far from both.</summary>
public class DifferentialEvolutionRules
{
    /// <summary>
    /// One side of the box. The lowest point is Share of the width from a limit, the upper one if FromAbove. With a
    /// negative Share it is outside, and the answer is on the limit. With a Jump, the value is lower on that limit than
    /// anywhere beside it.
    /// </summary>
    private sealed record Side(double Start, double Width, double Share, bool FromAbove, double Weight, bool Jump)
    {
        private static Generator<double> Shares { get; } = Generate.Frequency(
            (1, Generate.Constant(0.0)),
            (1, HardNumbers.Positive(-3, -1).Select(outside => -outside)),
            (4, HardNumbers.Positive(-4, -1)));

        public static Generator<Side> Draw { get; } = Generate.Build(
            Generate.Tuple(Generate.Between(-3, 3), HardNumbers.Unit),
            Shares,
            Generate.Boolean(),
            Generate.Tuple(HardNumbers.Positive(-2, 1), Generate.Between(0, 3)),
            (place, share, fromAbove, shape) => new Side(
                place.Item1 * place.Item2, place.Item2, share, fromAbove, shape.Item1, share <= 0 && shape.Item2 == 0));

        public double End => Start + Width;

        public double Limit => FromAbove ? End : Start;

        public double Lowest => Limit + (FromAbove ? -1 : 1) * Math.Max(Share, 0) * Width;

        /// <summary>How far x is from the bottom of the bowl, in or outside the box, as a share of the width.</summary>
        public double DistanceFrom(double x) => (FromAbove ? End - x : x - Start) / Width - Share;

        public double CostOf(double x) => Weight * Math.Pow(DistanceFrom(x), 2) + (Jump && x != Limit ? 1 : 0);
    }

    [Fact]
    public void Minimize_WhenTheLowestPointIsChosenFirst_GathersThere() =>
        Property.ForAll(
            Side.Draw.Array(1, 4),
            Generate.Between(0, 1_000_000),
            Generate.Boolean(),
            (sides, seed, linked) =>
            {
                Property.Cover(sides.Any(side => side.Share is > 0 and < 0.01), 40, "just inside a limit");
                Property.Cover(sides.Any(side => side.Share <= 0), 40, "on a limit");
                Property.Cover(sides.Any(side => side.Jump), 10, "a jump on the limit");

                // the square of the sum ties the inputs together. Beyond a limit it would move the lowest point
                linked &= sides.All(side => side.Share >= 0);
                double Cost(Vector<double> p) =>
                    sides.Select((side, i) => side.CostOf(p[i])).Sum()
                    + (linked ? Math.Pow(sides.Select((side, i) => side.DistanceFrom(p[i])).Sum(), 2) : 0);

                double[] lower = [.. sides.Select(side => side.Start)], upper = [.. sides.Select(side => side.End)];
                var found = new DifferentialEvolution(tolerance: 1e-6, maxIterations: 5000)
                    .Minimize(Cost, lower, upper, new Random(seed));

                Assert.Equal(TerminationReason.Converged, found.Reason);
                for (var i = 0; i < sides.Length; i++)
                {
                    Assert.InRange(found.Position[i], lower[i], upper[i]);
                    Assert.Equal(sides[i].Lowest, found.Position[i], 1e-5 * sides[i].Width);
                    if (sides[i].Jump) Assert.Equal(sides[i].Limit, found.Position[i]);
                }
            }).CheckOn(40);
}
