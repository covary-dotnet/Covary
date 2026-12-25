using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.Numerics.Tests.Sampling;

/// <summary>Both sides of what Draws answers, on chains that are made without a sampler.</summary>
public class DrawsLimitsTests
{
    [Fact]
    public void Answers_WhenDrawsAreIndependent_NeedAsManyAsTheSummariesSay()
    {
        // every draw counts as one here. The estimate of that can be a third off, so ask with twice as many as
        // needed, and with three quarters
        (string Name, int Needed, Func<Draws, Func<Vector<double>, double>, double> Ask, double Answer)[] questions =
        [
            ("the mean", 400, (draws, z) => draws.Mean(z), 0),
            ("the deviation", 400, (draws, z) => draws.StandardDeviation(z), 1),
            ("above 0", 400, (draws, z) => draws.Probability(p => z(p) > 0), 0.5),
            ("the median", 400, (draws, z) => draws.Quantile(z, 0.5), 0),
            ("the 2.5% point", 2000, (draws, z) => draws.Quantile(z, 0.025), -1.96),
            ("the 97.5% point", 2000, (draws, z) => draws.Quantile(z, 0.975), 1.96)
        ];

        foreach (var (name, needed, ask, answer) in questions)
            foreach (var (unit, shift) in Units.Zip([0, 1e6, -1e6]))
            {
                double With(double share)
                {
                    var z = StandardNormals((int)(share * needed / 4));
                    var draws = Made(z[0].Length, (chain, i) => (shift + z[chain][i]) * unit);
                    return ask(draws, p => p[0] / unit - shift);
                }

                // a median of 800 draws has a standard error of 1.25 / root(800) = 0.044, and the others less.
                // Allow 4
                Assert.Equal(answer, With(2), 0.18);
                var error = Assert.Throws<CalculationException>(() => With(0.75));
                Assert.True(error.Message.Contains($"and {needed} are needed"), $"{name}: {error.Message}");
            }
    }

    [Fact]
    public void Answers_WhenEveryDrawIsTheSame_CountThemAll()
    {
        // nothing is uncertain about such a value, so 4 chains of 100 are the 400 that a mean needs
        foreach (var value in new[] { 0, 0.1, 1e-6 / 3, 1 / 3.0, -1e6 / 3 })
        {
            var draws = Made(100, (_, _) => value);
            Assert.Equal(value, draws.Mean(p => p[0]), 1e-15 * Math.Abs(value));
            Assert.Equal(0, draws.StandardDeviation(p => p[0]), 1e-15 * Math.Abs(value));
            Assert.Equal(value, draws.Quantile(p => p[0], 0.5));

            Assert.Throws<CalculationException>(() => Made(99, (_, _) => value).Mean(p => p[0]));
        }
    }

    [Fact]
    public void Answers_WhenOneChainIsElsewhereOrWider_StopBeforeItMatters()
    {
        // 4 * 500 independent draws. In the first chain they are moved by some deviations, or wider
        var z = StandardNormals(500);
        foreach (var (unit, shift) in Units.Zip([0, 1e6, -1e6]))
        {
            Draws FirstIs(double off, double wider) => Made(
                500, (chain, i) => (shift + (chain == 0 ? off + wider * z[chain][i] : z[chain][i])) * unit);

            foreach (var draws in new[] { FirstIs(0, 1), FirstIs(0.1, 1), FirstIs(0, 1.1) })
            {
                // moved by 0.1 / 4 at most, and 4 standard errors of 1.25 / root(2000) = 0.028
                Assert.Equal(0, draws.Mean(p => p[0] / unit - shift), 0.14);
                Assert.Equal(0, draws.Quantile(p => p[0] / unit - shift, 0.5), 0.14);
            }

            foreach (var draws in new[] { FirstIs(1, 1), FirstIs(-1, 1), FirstIs(0, 2), FirstIs(1e6, 1) })
            {
                Assert.Throws<CalculationException>(() => draws.Mean(p => p[0]));
                Assert.Throws<CalculationException>(() => draws.StandardDeviation(p => p[0]));
                Assert.Throws<CalculationException>(() => draws.Quantile(p => p[0], 0.5));
                Assert.Throws<CalculationException>(() => draws.Probability(p => p[0] > shift * unit));
            }
        }
    }

    [Fact]
    public void Mean_WhenOneStayFarOutDecidesIt_Throws()
    {
        // one chain stays 1e6 deviations out for some draws in a row. n of them move the mean together, so 4,000 draws
        // tell as much about it as 4,000 / n. Their ranks are ordinary, and the median does not move
        var z = StandardNormals(1000);
        Draws WithStay(int length) =>
            Made(1000, (chain, i) => chain == 0 && i >= 200 && i < 200 + length ? 1e6 : z[chain][i]);

        Assert.Equal(2 * 1e6 / 4000, WithStay(2).Mean(p => p[0]), 0.1);
        Assert.Throws<CalculationException>(() => WithStay(40).Mean(p => p[0]));
        Assert.Throws<CalculationException>(() => WithStay(40).StandardDeviation(p => p[0]));
        Assert.Equal(0, WithStay(40).Quantile(p => p[0], 0.5), 0.1);
    }

    [Fact]
    public void Answers_WhenOneStepOfManyDiverged_Throw()
    {
        var z = StandardNormals(250);
        Draws With(bool divergence)
        {
            var diverged = Enumerable.Range(0, 4).Select(_ => new bool[250]).ToArray();
            diverged[2][100] = divergence;
            return Made(250, (chain, i) => z[chain][i], diverged);
        }

        Assert.Equal(0, With(false).Mean(p => p[0]), 0.13);
        var error = Assert.Throws<CalculationException>(() => With(true).Mean(p => p[0]));
        Assert.Contains("1 of 1000 draws had a step that diverged", error.Message);
        Assert.Throws<CalculationException>(() => With(true).StandardDeviation(p => p[0]));
        Assert.Throws<CalculationException>(() => With(true).Quantile(p => p[0], 0.5));
        Assert.Throws<CalculationException>(() => With(true).Probability(p => p[0] > 0));
    }

    [Fact]
    public void Answers_WhenAnArgumentIsNotValid_NameIt()
    {
        var draws = Made(100, (_, _) => 1);

        Assert.Throws<ArgumentNullException>("value", () => draws.Mean(null!));
        Assert.Throws<ArgumentNullException>("value", () => draws.StandardDeviation(null!));
        Assert.Throws<ArgumentNullException>("value", () => draws.Quantile(null!, 0.5));
        Assert.Throws<ArgumentNullException>("value", () => draws.EffectiveDraws(null!));
        Assert.Throws<ArgumentNullException>("value", () => draws.Values(null!));
        Assert.Throws<ArgumentNullException>("condition", () => draws.Probability(null!));

        // just inside 0 to 1 it is too few draws, and outside it is no probability
        foreach (var probability in new[] { 1e-6, 1 - 1e-6 })
            Assert.Throws<CalculationException>(() => draws.Quantile(p => p[0], probability));
        foreach (var probability in new[] { -1e-6, 1 + 1e-6, 50 })
            Assert.Throws<ArgumentOutOfRangeException>("probability", () => draws.Quantile(p => p[0], probability));
    }

    private static double[][] StandardNormals(int length)
    {
        var random = new Random(1);
        return [.. Enumerable.Range(0, 4).Select(_ => Normal.Standard.Sample(random, length))];
    }

    /// <summary>Four chains of one unknown, from a function of the chain and the draw.</summary>
    private static Draws Made(int length, Func<int, int, double> value, bool[][]? diverged = null) => new(
        [.. Enumerable.Range(0, 4).Select(chain => Matrix<double>.Create(length, 1, (i, _) => value(chain, i)))],
        diverged);
}
