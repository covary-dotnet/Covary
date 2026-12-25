using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>
/// Paths of Nuts, on densities where the share of draws up to any value has a formula. <see cref="Bias"/> says how a
/// small fault shows, and how often chance looks like one.
/// </summary>
/// <remarks>
/// A path that is right but slow passes, also with a wrong gradient: the weights make up for it. Whole runs, with their
/// warm-up, are for <see cref="CalibrationRules"/>.
/// </remarks>
public class SamplerRules
{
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
}
