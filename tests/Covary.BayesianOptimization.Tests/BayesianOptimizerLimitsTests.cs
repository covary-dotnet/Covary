using static Covary.Numerics.Tests.UnitSizes;

namespace Covary.BayesianOptimization.Tests;

/// <summary>Both sides of the boxes, points and scores that a search takes.</summary>
public class BayesianOptimizerLimitsTests
{
    [Fact]
    public void Constructor_ForABoxOfAnySize_NeedsAWidthAboveZeroThatADoubleCanHold()
    {
        foreach (var unit in Units)
            foreach (var lower in new[] { 0, unit, -unit, 1e6 * unit })
            {
                // from a box with only its two ends in it to one that is a million wide
                foreach (var upper in new[] { Math.BitIncrement(lower), lower + unit, lower + 1e6 * unit })
                    AssertTakesOnlyTheBox(lower, upper);

                foreach (var upper in new[] { lower, Math.BitDecrement(lower), lower - unit })
                    Assert.Throws<ArgumentException>("upper", () => Search(lower, upper));
            }

        // the largest double is 1.797e308
        AssertTakesOnlyTheBox(-0.89e308, 0.89e308);
        Assert.Throws<ArgumentException>("upper", () => Search(-0.9e308, 0.9e308));
    }

    [Fact]
    public void Constructor_WhenThereIsNoRandom_Throws() =>
        Assert.Throws<ArgumentNullException>(
            "random", () => new BayesianOptimizer([0], [1], Goal.Maximize, random: null!));

    [Fact]
    public void ObserveAndPredict_ForScoresOfAnySize_AnswerUpToTheLimit()
    {
        // two scores are the same distance above and below their average, so halfway between them the model says that
        // average. Upside down it says the same
        foreach (var unit in Units)
            foreach (var goal in new[] { Goal.Maximize, Goal.Minimize })
                foreach (var size in new[] { 1e-6, 1, 1e6, 1e150 })
                    foreach (var average in new[] { 0, 1000 * size })
                    {
                        if (average + size > 1e150) continue;
                        var search = Search(-unit, unit, goal);
                        search.Observe([-unit], average - size);
                        search.Observe([unit], average + size);

                        Assert.Equal(average + (goal == Goal.Maximize ? size : -size), search.Best.Score);
                        var (mean, variance) = search.Predict([0]);
                        Assert.Equal(0, (mean - average) / size, 1e-9);
                        Assert.InRange(Math.Sqrt(variance) / size, 0.1, 2);
                    }

        foreach (var score in new[] { Math.BitIncrement(1e150), 1e151, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>("score", () => Search(0, 1).Observe([0], score));
            Assert.Throws<ArgumentOutOfRangeException>("score", () => Search(0, 1).Observe([0], -score));
        }
    }

    [Fact]
    public void Predict_BeforeTwoScoresDiffer_ThrowsUntilTheyAreMoreThanRoundingApart()
    {
        // 2.2e-16 is a last digit. Two scores have a deviation of 1 / root(2) of their distance, and up to 1e-15 of
        // their average that is only rounding
        foreach (var unit in Units)
            foreach (var sign in new[] { 1, -1 })
            {
                BayesianOptimizer After(double digits)
                {
                    var search = Search(0, 1);
                    search.Observe([0], sign * unit);
                    search.Observe([1], sign * unit * (1 + digits * 2.2204e-16));
                    return search;
                }

                foreach (var digits in new[] { 0, 1, 5 })
                    Assert.Throws<InvalidOperationException>(() => After(digits).Predict([0.5]));
                foreach (var digits in new[] { 8, 100, 1e10 })
                    Assert.Equal(1 + digits * 1.1102e-16, After(digits).Predict([0.5]).Mean / (sign * unit), 1e-14);

                // failures count as the worst score, so with one score they are all equal
                var failed = Search(0, 1);
                failed.ObserveFailure([0]);
                failed.ObserveFailure([1]);
                Assert.Throws<InvalidOperationException>(() => failed.Predict([0.5]));
                failed.Observe([0.5], sign * unit);
                Assert.Throws<InvalidOperationException>(() => failed.Predict([0.5]));
            }

        // doubles are 1/8 apart here
        var large = Search(0, 1);
        large.Observe([0], 1e15);
        large.Observe([1], 1e15 + 0.25);
        Assert.Throws<InvalidOperationException>(() => large.Predict([0.5]));
    }

    [Fact]
    public void ObserveFailure_ForScoresInAnyUnits_CountsAsExactlyTheWorst()
    {
        foreach (var (width, height) in UnitPairs)
            foreach (var goal in new[] { Goal.Maximize, Goal.Minimize })
            {
                // the worst score on the left and a failure on the right, so the curve is the same on both sides
                var better = goal == Goal.Maximize ? height : -height;
                var search = Search(0, 4 * width, goal);
                search.Observe([0], 7 * height);
                search.Observe([2 * width], 7 * height + better);
                search.ObserveFailure([4 * width]);

                foreach (var x in new[] { 0, 0.5, 1 })
                    Assert.Equal(
                        search.Predict([x * width]).Mean / height,
                        search.Predict([(4 - x) * width]).Mean / height, 1e-9);
                Assert.Equal(7 * height + better, search.Best.Score);
            }
    }

    private static BayesianOptimizer Search(double lower, double upper, Goal goal = Goal.Maximize) =>
        new([lower], [upper], goal, new Random(1));

    private static void AssertTakesOnlyTheBox(double lower, double upper)
    {
        var search = Search(lower, upper);
        Assert.InRange(search.Suggest().X[0], lower, upper);

        // the model has a say from the fourth try on
        search.Observe([lower], 1);
        search.Observe([upper], 2);
        search.ObserveFailure([lower]);
        Assert.Equal([upper], search.Best.X.ToArray());
        Assert.InRange(search.Suggest().X[0], lower, upper);

        foreach (var x in new[] { Math.BitDecrement(lower), Math.BitIncrement(upper), double.NaN })
        {
            Assert.Throws<ArgumentException>("x", () => search.Observe([x], 1));
            Assert.Throws<ArgumentException>("x", () => search.ObserveFailure([x]));
            Assert.Throws<ArgumentException>("x", () => search.Predict([x]));
        }
    }
}
