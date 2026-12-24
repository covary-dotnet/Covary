using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Samplers, on densities where the share of draws up to any value has a formula. <see cref="Bias"/> says how a small
/// fault shows, and how often chance looks like one.
/// </summary>
public class SamplerRules
{
    [Fact]
    public void Metropolis_ForAnyDensity_DrawsWithoutBias()
    {
        const int warmUp = 500;
        var bias = new Bias();
        var (sum, count) = (0.0, 0);
        Property.ForAll(KnownTarget.WithUnknowns(most: 8), Bias.Seed, (target, seed) =>
        {
            Property.Cover(target.Unknowns.Any(x => x.Slope != 0), 20, "unknowns that depend on each other");
            Property.Cover(target.Unknowns.Any(x => !x.Shape.IsFree), 50, "a limit");
            Property.Cover(target.Unknowns.Any(x => x.HasFarLimits), 50, "a limit that is far away");

            // begin in a draw of the target, and near it: with a spread that is small beside the distance to a limit
            // with 8 unknowns a warm-up of 500 is short, and the first 500 draws are off by 0.004. The next are not
            var random = new PhiloxRandom(seed);
            var start = target.Draw(random);
            double[] spread = [.. target.Unknowns.Select((x, i) => 0.1 * Math.Min(
                x.Unit, Math.Min(start[i] - target.Lower[i], target.Upper[i] - start[i])))];
            var draws = Metropolis.Sample(
                target.LogDensity,
                start.AsSpan(),
                spread,
                random,
                2 * warmUp,
                target.Lower,
                target.Upper,
                warmUpPerChain: warmUp);

            foreach (var error in AddErrors(bias, target, draws)) (sum, count) = (sum + error * error, count + 1);
        }).CheckOn(30, turns: 6);

        bias.AssertNone();

        // chains that never move have no bias either, but then the average of F(x) is anywhere from 0 to 1, and its
        // error is root(1 / 12) = 0.29. It is about 0.04 for these
        Assert.InRange(Math.Sqrt(sum / count), 0, 0.1);
    }

    /// <summary>
    /// Gives how far the average of F(x) is from 1/2 for each unknown, over the second half of each chain.
    /// </summary>
    private static double[] AddErrors(Bias bias, KnownTarget target, Draws draws)
    {
        // F(x) is uniform, with a mean of 1/2, and a mean of (F(x) - 1/2)^2 of 1/12. The first shows draws that lie too
        // low, and the second draws that lie too close together
        var n = target.Unknowns.Length;
        var (middle, width) = (new double[n], new double[n]);
        var (place, count) = (0, 0);
        var perChain = draws.Values(_ => 0).Length / ChainStart.Chains;
        draws.Values(x =>
        {
            // one chain comes after the other
            if (place++ % perChain < perChain / 2) return 0;

            count++;
            var uniforms = target.Uniforms(x);
            for (var i = 0; i < n; i++)
            {
                var distance = uniforms[i] - 0.5;
                middle[i] += distance;
                width[i] += distance * distance - 1 / 12.0;
            }

            return 0;
        });

        for (var i = 0; i < n; i++)
        {
            (middle[i], width[i]) = (middle[i] / count, width[i] / count);
            bias.Add($"unknown {i + 1} of {n}, middle", middle[i]);
            bias.Add($"unknown {i + 1} of {n}, width", width[i]);
        }

        // two unknowns of one chain can be off together, so they count as one error
        foreach (var shape in Enumerable.Range(0, n).GroupBy(i => target.Unknowns[i].Shape.Name))
        {
            bias.Add($"{shape.Key}, middle", shape.Sum(i => middle[i]));
            bias.Add($"{shape.Key}, width", shape.Sum(i => width[i]));
        }

        return middle;
    }

    [Fact]
    public void NutsPath_FromADrawOfTheDensity_EndsInOne()
    {
        const int starts = 100;
        var bias = new Bias();
        Property.ForAll(KnownTarget.WithUnknowns(most: 4), Generate.Between(1, 30), Bias.Seed, (target, tenths, seed) =>
        {
            var random = new PhiloxRandom(seed);
            var limits = Limits.Checked(target.Draw(random).AsSpan(), target.Lower, target.Upper);

            // about the shape of the density, which a warm-up would learn. The path moves y, the log of an unknown with
            // a limit, and any shape gives right draws
            var n = target.Unknowns.Length;
            var units = Vector<double>.Create(n, i => target.Unknowns[i].Unit);
            var sizes = limits.FirstSteps(limits.ToFree(target.Draw(random)), units);
            var shape = Matrix<double>.Create(n, n, (i, j) =>
                i == j ? sizes[i] : j == i - 1 ? target.Unknowns[i].Slope * sizes[i] : 0);
            Evaluation<double> DensityAt(Vector<double> y) => limits.EvaluateAt(target.LogDensityAndGradient, y);
            var path = new HamiltonianPath(DensityAt, shape, stepSize: tenths / 10.0, random);

            var ends = new double[n][];
            for (var i = 0; i < n; i++) ends[i] = new double[starts];
            for (var k = 0; k < starts; k++)
            {
                var y = limits.ToFree(target.Draw(random));
                var end = path.Next(y, DensityAt(y)).Position;
                var uniforms = target.Uniforms(limits.FromFree(end));
                for (var i = 0; i < n; i++) ends[i][k] = uniforms[i];
            }

            for (var i = 0; i < n; i++) bias.Add(target.Unknowns[i].Shape.Name, ends[i], u => u, u => u);
        }).CheckOn(200, turns: 3);

        bias.AssertNone();
    }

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
            // one estimate is rough: among 500 of them the lowest share was 0.29, and the highest 1.5
            Assert.InRange(share, 0.1, 2.5);
            (sum, count) = (sum + share, count + 1);

            // Mean asks for 400
            if (effective <= 1000) return;
            var rounding = 1e-12 * chains.Unit * (1 + Math.Abs(chains.Offset));
            Assert.Equal(draws.Values(p => p[0]).Average(), draws.Mean(p => p[0]), rounding);
        }).CheckOn(25);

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
