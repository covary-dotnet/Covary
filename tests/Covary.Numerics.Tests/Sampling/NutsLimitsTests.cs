using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>Both sides of what Nuts accepts of a gradient, a step and its target.</summary>
public class NutsLimitsTests
{
    [Fact]
    public void Sample_WhenAGradientIsWrong_AllowsOnePercentInEveryUnknown()
    {
        // three normals in different units. The slope between two points is exact for a normal, so only rounding is
        // added to the 1%
        foreach (var shift in new[] { 0, 1e6 })
            for (var wrong = 0; wrong < 3; wrong++)
            {
                Draws WithFactor(double factor) => Nuts.Sample(
                    p =>
                    {
                        var z = Vector<double>.Create(3, i => p[i] / Units[i] - shift);
                        return new(-z.Dot(z) / 2, Vector<double>.Create(
                            3, i => (i == wrong ? factor : 1) * -z[i] / Units[i]));
                    },
                    [.. Units.Select(unit => shift * unit)], Units, new Random(1),
                    drawsPerChain: 100, warmUpPerChain: 100);

                foreach (var factor in new[] { 0.991, 1, 1.009 })
                    Assert.Equal(400, WithFactor(factor).Values(p => p[0]).Length);

                foreach (var factor in new[] { 0.989, 1.011, 0, -1, 100 })
                {
                    var error = Assert.Throws<CalculationException>(() => WithFactor(factor));
                    Assert.StartsWith($"The gradient by p[{wrong}] is ", error.Message);
                }
            }
    }

    [Fact]
    public void Sample_WhenAGradientIsNotFinite_ThrowsOnlyWhereADrawCouldBe()
    {
        foreach (var unit in Units)
            foreach (var value in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
            {
                Draws FailsBeyond(double deviations) => Nuts.Sample(
                    p =>
                    {
                        var z = p[0] / unit;
                        return new(-z * z / 2, [z > deviations ? value : -z / unit]);
                    },
                    [0], [unit], new Random(1), drawsPerChain: 300, warmUpPerChain: 300);

                Assert.Equal(1_200, FailsBeyond(100).Values(p => p[0]).Length);
                var error = Assert.Throws<CalculationException>(() => FailsBeyond(2));
                Assert.Contains($"The gradient by p[0] is {value} at p = [", error.Message);
            }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void Sample_WhenAGradientHasAnotherLength_NamesTheFunction(int length)
    {
        Assert.Throws<ArgumentException>("logDensity", () => Nuts.Sample(
            p => new(-p.Dot(p) / 2, new Vector<double>(length)), [0, 0], [1, 1], new Random(1)));
    }

    [Fact]
    public void Sample_WhenTheTargetAcceptanceIsCloseToZeroOrOne_NeedsItInside()
    {
        Draws WithTarget(double target) => Nuts.Sample(
            p => new(-p.Dot(p) / 2, -p), [0], [1], new Random(1),
            drawsPerChain: 100, warmUpPerChain: 100, targetAcceptance: target);

        foreach (var target in new[] { 1e-6, 0.5, 1 - 1e-6 })
            Assert.Equal(400, WithTarget(target).Values(p => p[0]).Length);

        foreach (var target in new[] { -1e-6, 1 + 1e-6, 95 })
            Assert.Throws<ArgumentOutOfRangeException>("targetAcceptance", () => WithTarget(target));
    }

    [Fact]
    public void Next_WhenTheEnergyIsOff_DivergesFromOneThousand()
    {
        // level ground that lies lower everywhere but at the start. The push stays as it is, so the drop is the error
        foreach (var unit in Units)
            foreach (var constant in new[] { 0, 1e6 })
            {
                bool Diverges(double drop)
                {
                    Evaluation<double> Density(Vector<double> x) => new(x[0] == 0 ? constant : constant - drop, [0]);
                    var shape = Matrix<double>.Create(1, 1, (_, _) => unit);
                    var path = new HamiltonianPath(Density, shape, stepSize: 1, new Random(1));
                    path.Next([0], Density([0]));
                    return path.HasDiverged;
                }

                Assert.False(Diverges(999));
                Assert.True(Diverges(1001));
            }
    }
}
