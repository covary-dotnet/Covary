using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>What <see cref="Draws"/> says about chains whose effective draws are known.</summary>
public class DrawsRules
{
    // x[t] = r * x[t - 1] + root(1 - r^2) * z is an autoregressive chain, where the correlation at lag k is r^k. So n
    // draws tell as much about the mean as n / (1 + 2 * sum(r^k)) = n * (1 - r) / (1 + r) independent ones
    [Fact]
    public void EffectiveDraws_OfAnAutoregressiveChain_FollowTheFormula()
    {
        var (sum, count) = (0.0, 0);
        Property.ForAll(Chains, chains =>
        {
            var hasSettled = chains.FirstIsOff == 0 && chains.FirstIsWider == 1;
            Property.Cover(!hasSettled, 20, "a chain that is elsewhere, or wider");

            var draws = new Draws(chains.Values());
            var effective = draws.EffectiveDraws(p => p[0]);
            if (!hasSettled)
            {
                // whatever their number, they tell little about the mean
                Assert.InRange(effective, 1, 40);
                var error = Assert.Throws<CalculationException>(() => draws.Mean(p => p[0]));
                Assert.Contains("has not settled", error.Message);
                return;
            }

            var r = chains.Correlation;
            var share = effective / (4 * chains.Length * (1 - r) / (1 + r));
            // one estimate is rough, so only a large fault shows here
            Assert.InRange(share, 0.1, 2.5);
            (sum, count) = (sum + share, count + 1);

            // Mean asks for 400
            if (effective <= 1000) return;
            var rounding = 1e-12 * chains.Unit * (1 + Math.Abs(chains.Offset));
            Assert.Equal(draws.Values(p => p[0]).Average(), draws.Mean(p => p[0]), rounding);
        }).CheckOn(25, turns: 2);

        // their average is not rough, and shows an error of the formula
        Assert.Equal(1, sum / count, 0.05);
    }

    private static Generator<ManyChains> Chains { get; } = Generate.Build(
        Generate.Between(0, 9).Select(tenths => tenths / 10.0),
        Generate.Between(300, 1000),
        Generate.Elements(0, 0, 0, 3, 1e6),
        Generate.Elements(1, 1, 1, 5),
        HardNumbers.Offset,
        HardNumbers.Unit,
        Bias.Seed,
        (correlation, length, off, wider, offset, unit, seed) =>
            new ManyChains(correlation, length, off, wider, offset, unit, seed));

    /// <summary>Four chains that vary by a Unit around the Offset. The first can be off by some, or be wider.</summary>
    private sealed record ManyChains(
        double Correlation, int Length, double FirstIsOff, int FirstIsWider, double Offset, double Unit, long Seed)
    {
        public Matrix<double>[] Values()
        {
            var random = new PhiloxRandom(Seed);
            return [.. Enumerable.Range(0, 4).Select(chain =>
            {
                var (off, width) = chain == 0 ? (FirstIsOff, FirstIsWider) : (0, 1);
                var x = Normal.Standard.Sample(random);
                var values = new Matrix<double>(Length, 1);
                for (var t = 0; t < Length; t++)
                {
                    values[t, 0] = Unit * (Offset + off + width * x);
                    x = Correlation * x + Math.Sqrt(1 - Correlation * Correlation) * Normal.Standard.Sample(random);
                }

                return values;
            })];
        }
    }
}
