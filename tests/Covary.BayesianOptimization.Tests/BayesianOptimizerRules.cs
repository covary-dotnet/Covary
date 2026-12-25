using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.BayesianOptimization.Tests;

public class BayesianOptimizerRules
{
    /// <summary>
    /// A hill with its top at Top, from 0 to 1 in each input. At a distance of 1 it is lower by Steepness.
    /// </summary>
    private sealed record Hill(double[] Top, int Steepness, double Unit, double Offset, double ScoreUnit, int Seed);

    private static readonly Generator<Hill> Hills =
        from top in Generate.Between(0, 10).Select(tenths => tenths / 10.0).Array(1, 2)
        from steepness in Generate.Between(1, 9)
        from unit in HardNumbers.Unit
        from offset in Generate.Elements(0.0, 1, -1000)
        from scoreUnit in HardNumbers.Unit
        from seed in Generate.Between(0, 1000)
        select new Hill(top, steepness, unit, offset, scoreUnit, seed);

    [Fact]
    public void Suggest_ForAHillAnywhere_ClimbsToTheTopInSixteenTries() =>
        Property.ForAll(Hills, Generate.Elements(Goal.Maximize, Goal.Minimize), (hill, goal) =>
        {
            Property.Cover(hill.Top.Any(top => top is 0 or 1), 10, "the top on an edge");
            var sign = goal == Goal.Maximize ? 1 : -1;
            double[] lower = [.. hill.Top.Select(_ => hill.Offset * hill.Unit)];
            double[] upper = [.. lower.Select(from => from + hill.Unit)];
            var search = new BayesianOptimizer(lower, upper, goal, new PhiloxRandom(hill.Seed));

            for (var i = 0; i < 16; i++)
            {
                // Observe refuses a point outside the box
                var x = search.Suggest().X;
                search.Observe(x, sign * hill.ScoreUnit * (100 - hill.Steepness * SquaredDistance(x)));
            }

            // within a tenth of the range
            Assert.InRange(SquaredDistance(search.Best.X), 0, 0.01);

            double SquaredDistance(Vector<double> x) =>
                hill.Top.Select((top, i) => Math.Pow((x[i] - lower[i]) / hill.Unit - top, 2)).Sum();
        }).CheckOn(5, turns: 2);

    [Fact]
    public void Suggest_AfterAnyTries_ExpectsAtLeastHalfOfWhatOtherPointsDo() =>
        Property.ForAll(
            Generate.Tuple(Generate.Between(0, 8), Generate.Between(0, 8), Generate.Between(-9, 9)).Array(4, 9),
            Generate.Between(0, 1000),
            (tries, seed) =>
            {
                Property.Assume(tries.DistinctBy(x => x.Item3).Count() > 1);
                var search = new BayesianOptimizer([0, 0], [8, 8], Goal.Maximize, new PhiloxRandom(seed));
                foreach (var (a, b, score) in tries) search.Observe([a, b], score);

                // the gain is over the highest mean at a point that was tried
                var best = tries.Max(x => search.Predict([x.Item1, x.Item2]).Mean);
                var next = search.Suggest();
                var expected = next.ExpectedImprovement!.Value;
                var there = Improvement.LogExpected(search.Predict(next.X), best);
                Assert.Equal(1, Math.Exp(there) / expected, 1e-9);

                // Suggest climbs from the best 3 of 1,000 points and from the best try, so it can miss a narrow hill
                var others = new PhiloxRandom(seed, stream: 1);
                for (var i = 0; i < 200; i++)
                {
                    var other = search.Predict([8 * others.NextDouble(), 8 * others.NextDouble()]);
                    Assert.InRange(Math.Exp(Improvement.LogExpected(other, best)), 0, 2 * expected);
                }
            }).CheckOn(100);

    [Fact]
    public void Suggest_InOtherUnitsOrUpsideDown_IsAsGood() =>
        Property.ForAll(
            Generate.Tuple(Generate.Between(0, 8), Generate.Between(0, 8), Generate.Between(-9, 9)).Array(1, 9),
            Generate.Between(-60, 60),
            Generate.Between(-60, 60),
            (tries, power, scorePower) =>
            {
                Property.Cover(tries.Length >= 4, 40, "enough tries for the model");

                // a power of 2 is not rounded, so the model is the same, and only the log of the gain is rounded
                // differently. A score of -9 stands for a failure
                var (unit, scoreUnit) = (Math.ScaleB(1, power), Math.ScaleB(1, scorePower));
                var expected = new BayesianOptimizer([1, -2], [2, 0], Goal.Maximize, new PhiloxRandom(1));
                var actual = new BayesianOptimizer(
                    [unit, -2 * unit], [2 * unit, 0], Goal.Minimize, new PhiloxRandom(1));

                foreach (var (first, second, score) in tries)
                {
                    var (a, b) = (1 + first / 8.0, -second / 4.0);
                    if (score == -9)
                    {
                        expected.ObserveFailure([a, b]);
                        actual.ObserveFailure([a * unit, b * unit]);
                        continue;
                    }

                    expected.Observe([a, b], score);
                    actual.Observe([a * unit, b * unit], -score * scoreUnit);
                }

                var (wanted, next) = (expected.Suggest(), actual.Suggest());
                double[] same = [next.X[0] / unit, next.X[1] / unit];
                if (tries.Length < 4) Assert.Equal(wanted.X.ToArray(), same); // the model has no say yet

                // two hills can be equally high, so compare the gain and the prediction, and not the point itself
                Assert.Equal(wanted.ExpectedImprovement is null, next.ExpectedImprovement is null);
                if (wanted.ExpectedImprovement is not { } gain) return;

                Assert.Equal(gain, next.ExpectedImprovement!.Value / scoreUnit, 1e-5 * gain);
                var (here, there) = (expected.Predict(same), actual.Predict(next.X));
                Assert.Equal(here.Mean, -there.Mean / scoreUnit, 1e-9);
                Assert.Equal(here.StandardDeviation, there.StandardDeviation / scoreUnit, 1e-9);
            }).CheckOn(100);
}
