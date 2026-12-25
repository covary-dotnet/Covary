using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

namespace Covary.BayesianOptimization.Tests;

public class BayesianOptimizerTests
{
    [Fact]
    public void Suggest_WhenBakingBread_FindsTheBestTemperatureAndTime()
    {
        var search = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(1));

        Run(search, Bake, tries: 15);

        // 0.1 below the perfect 10 is about 6 degrees off, or 3 minutes
        Assert.InRange(search.Best.Score, 9.9, 10);
        Assert.Equal(200, search.Best.X[0], tolerance: 7);
        Assert.Equal(35, search.Best.X[1], tolerance: 4);
    }

    [Fact]
    public void Suggest_WhenComparedWithRandomSearch_GetsMuchCloserInTheSameTries()
    {
        // the Branin function, a common test: three equally low valleys, all 0.397887, in a box where most is above 20
        // the median over 9 searches, so that one lucky or unlucky run decides nothing. Their seeds are drawn, because
        // neighbouring seeds of Random are related
        const int Tries = 20;
        var suggested = new double[9];
        var random = new double[9];

        var seeds = new Random(1);

        for (var i = 0; i < suggested.Length; i++)
        {
            var search = new BayesianOptimizer([-5, 0], [10, 15], Goal.Minimize, new Random(seeds.Next()));
            Run(search, Branin, Tries);
            suggested[i] = search.Best.Score - 0.397887;

            var generator = new Random(seeds.Next());
            random[i] = Enumerable
                .Range(0, Tries)
                .Min(_ => Branin([-5 + 15 * generator.NextDouble(), 15 * generator.NextDouble()])) - 0.397887;
        }

        var gap = ((ReadOnlySpan<double>)suggested).Median();
        var randomGap = ((ReadOnlySpan<double>)random).Median();

        Assert.True(gap < randomGap / 3, $"{gap} is not a third of {randomGap}");
    }

    [Fact]
    public void Suggest_WhenLowIsGood_MirrorsTheSearchWhereHighIsGood()
    {
        var highest = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(3));
        var lowest = new BayesianOptimizer([150, 10], [250, 60], Goal.Minimize, new Random(3));

        Run(highest, Bake, tries: 8);
        Run(lowest, x => -Bake(x), tries: 8);

        Assert.Equal(highest.Suggest().X.ToArray(), lowest.Suggest().X.ToArray());
        Assert.Equal(highest.Best.X.ToArray(), lowest.Best.X.ToArray());
        Assert.Equal(highest.Best.Score, -lowest.Best.Score);
        Assert.Equal(highest.Predict([200, 35]).Mean, -lowest.Predict([200, 35]).Mean);
    }

    [Fact]
    public void Suggest_WhenGivenTheSameSeedAndScores_RepeatsTheSearch()
    {
        var first = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(5));
        var second = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(5));

        Run(first, Bake, tries: 7);
        Run(second, Bake, tries: 7);

        // looking at a prediction, or asking twice, does not change what comes next
        second.Predict([180, 20]);
        second.Suggest();

        Assert.Equal(first.Suggest().X.ToArray(), second.Suggest().X.ToArray());
    }

    [Fact]
    public void Suggest_WhenOldResultsAreObservedFirst_GoesOnFromThem()
    {
        var search = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(1));
        Vector<double>[] old = [[160, 20], [180, 50], [205, 30], [220, 45], [240, 15]];
        foreach (var x in old) search.Observe(x, Bake(x));

        // the best of the old ones is 9.69, and five more tries are few unless it learns from them
        Run(search, Bake, tries: 5);

        Assert.InRange(search.Best.Score, 9.9, 10);
    }

    [Fact]
    public void Suggest_WhenAskedTwice_GivesTheSameAnswerUntilAResultComesIn()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));

        var next = search.Suggest().X;
        Assert.Equal(next.ToArray(), search.Suggest().X.ToArray());

        search.Observe(next, 1);
        Assert.NotEqual(next.ToArray(), search.Suggest().X.ToArray());
    }

    [Theory]
    [InlineData(0)] // the first point is not chosen by the model
    [InlineData(5)]
    public void Suggest_WhenTheCallerChangesThePoint_KeepsItsOwn(int tries)
    {
        var search = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(1));
        Run(search, Bake, tries);

        var next = search.Suggest();
        var x = next.X.ToArray();
        next.X[0] = 0;

        Assert.Equal(x, search.Suggest().X.ToArray());
        Assert.Equal(next.ExpectedImprovement, search.Suggest().ExpectedImprovement);
    }

    [Fact]
    public void Suggest_WhenStoppedAtASmallImprovement_HasFoundTheBest()
    {
        var search = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(1));

        for (var i = 0; i < 30; i++)
        {
            // null for the first tries, which is not below 0.01, so they do not stop it
            var next = search.Suggest();
            if (next.ExpectedImprovement < 0.01) break;
            search.Observe(next.X, Bake(next.X));
        }

        Assert.InRange(search.Suggest().ExpectedImprovement!.Value, 0, 0.01);
        Assert.InRange(search.Best.Score, 9.9, 10);
    }

    [Fact]
    public void Suggest_WhenTheBestIsACorner_ReachesItAndStaysInTheBox()
    {
        // the best is a corner, and Observe refuses anything past it, such as 0.7 plus a rounding error
        var search = new BayesianOptimizer([0.1, -3], [0.7, -1], Goal.Maximize, new Random(1));

        Run(search, x => x[0] - x[1], tries: 12);

        Assert.Equal([0.7, -3], search.Best.X.ToArray());
    }

    [Fact]
    public void Suggest_WhenEveryScoreIsEqual_ExploresTheLargestGap()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        foreach (var x in (double[])[0, 0.1, 0.2, 0.3, 1]) search.Observe([x], 5);

        Assert.Equal(0.65, search.Suggest().X[0], tolerance: 0.1);
    }

    [Fact]
    public void Suggest_WhenScoresDifferOnlyByRounding_SearchesAsIfTheyWereEqual()
    {
        // 0.1 + 0.2 is 0.30000000000000004, and a model of that difference would fail to train
        var equal = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        var rounded = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));

        Run(equal, _ => 0.3, tries: 15);
        Run(rounded, x => x[0] < 0.5 ? 0.3 : 0.1 + 0.2, tries: 15);

        Assert.Equal(equal.Suggest().X[0], rounded.Suggest().X[0], tolerance: 1e-3);
    }

    [Fact]
    public void Suggest_WhenExactScoresCloseInOnTheBest_KeepsGoing()
    {
        // the Forrester function, a common test. Near its lowest value, -6.02074, the tries are very close together
        // without the least noise of GaussianProcess, rounding spoiled the model, and this search stopped after 28
        var search = new BayesianOptimizer([0], [1], Goal.Minimize, new Random(8));

        Run(search, x => Math.Pow(6 * x[0] - 2, 2) * Math.Sin(12 * x[0] - 4), tries: 30);

        Assert.Equal(-6.02074, search.Best.Score, tolerance: 1e-5);
    }

    [Fact]
    public void ExpectedImprovement_WhenSuggestRepeatsAPoint_ShowsThatNothingBetterIsExpected()
    {
        // the lowest is -1.2 at 8, in a narrow dip that the first tries miss. The model settles on 0
        var search = new BayesianOptimizer([0], [10], Goal.Minimize, new PhiloxRandom(seed: 2));
        double Score(double t) => 0.1 * t - 2 * Math.Exp(-(t - 8) * (t - 8) / 0.1);

        Assert.Null(search.Suggest().ExpectedImprovement); // the first tries are not chosen by the model
        Run(search, x => Score(x[0]), tries: 3);
        Assert.InRange(search.Suggest().ExpectedImprovement!.Value, 0.01, 1);

        Run(search, x => Score(x[0]), tries: 9);
        Assert.Equal(0, search.Suggest().X[0]);
        Assert.Equal(0, search.Best.X[0]);
        Assert.InRange(search.Suggest().ExpectedImprovement!.Value, 0, 1e-6);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1000)]
    public void ExpectedImprovement_WhenCompared_IsTheAverageGainInTheUnitsOfTheScore(double unit)
    {
        var search = new BayesianOptimizer([0], [10], Goal.Minimize, new Random(1));
        double[] tried = [0, 2, 5, 7, 10];
        foreach (var x in tried) search.Observe([x], unit * Math.Sin(x));

        // the average of max(best - score, 0), where low is good and best is the lowest mean at the points tried
        var next = search.Suggest();
        var best = tried.Min(x => search.Predict([x]).Mean);
        var (mean, variance) = search.Predict(next.X);
        var score = Normal.FromVariance(mean, variance);
        var lowest = Math.Min(mean, best) - 12 * score.StandardDeviation;
        var expected = Integral.Between(s => (best - s) * score.Density(s), lowest, best);

        Assert.Equal(1, next.ExpectedImprovement!.Value / expected, tolerance: 1e-6);
    }

    [Fact]
    public void ExpectedImprovement_WhenEveryScoreIsEqual_IsNull()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));

        Run(search, _ => 5, tries: 5);

        Assert.Null(search.Suggest().ExpectedImprovement);
    }

    [Fact]
    public void ObserveFailure_WhenTriesFail_MovesAwayFromThem()
    {
        // it gets better to the right, but fails above 0.7
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        for (var i = 0; i < 15; i++)
        {
            var next = search.Suggest().X;
            if (next[0] > 0.7) search.ObserveFailure(next);
            else search.Observe(next, next[0]);
        }

        Assert.Equal(0.7, search.Best.X[0], tolerance: 0.05);
    }

    [Fact]
    public void ObserveFailure_WhenThereAreScores_CountsAsTheWorstOne()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Minimize, new Random(1));
        search.Observe([0], 1);
        search.Observe([0.5], 3);
        search.ObserveFailure([1]);

        // low is good here, so the worst is 3
        Assert.Equal(3, search.Predict([1]).Mean, tolerance: 0.2);
    }

    [Fact]
    public void ObserveFailure_WhenEveryTryFails_KeepsSuggestingNewPoints()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Minimize, new Random(1));
        var tried = new HashSet<double>();

        for (var i = 0; i < 6; i++)
        {
            var next = search.Suggest().X;
            Assert.True(tried.Add(next[0]));
            search.ObserveFailure(next);
        }

        Assert.Throws<InvalidOperationException>(() => search.Best);
    }

    [Fact]
    public void Predict_WhenFarFromEveryTry_IsLessSure()
    {
        var search = new BayesianOptimizer([0], [10], Goal.Minimize, new Random(1));
        foreach (var x in (double[])[0, 1, 2, 3, 4]) search.Observe([x], 50 + Math.Sin(x));

        // the scores are exact, so the model should pass through them, in their own units
        Assert.Equal(50 + Math.Sin(2), search.Predict([2]).Mean, tolerance: 0.05);
        Assert.InRange(search.Predict([2]).StandardDeviation, 0, 0.05);
        Assert.True(search.Predict([9]).StandardDeviation > 5 * search.Predict([2.5]).StandardDeviation);
    }

    [Fact]
    public void Predict_WhenAShortLengthScaleFitsSlightlyBetter_KeepsTheMoreTypicalOne()
    {
        // training can stop at a length scale of 0.028 or of 0.567. The short one has the higher likelihood, by a
        // factor of 1.1, but the prior makes the long one 17 times as likely. The numbers are from SciPy
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        double[] x = [0.3, 0.6, 0.95, 1, 0.9, 0];
        double[] scores = [0.1, 0.1, -0.3, 0.3, 0.4, -0.2];
        for (var i = 0; i < x.Length; i++) search.Observe([x[i]], scores[i]);

        var prediction = search.Predict([0.45]);

        Assert.Equal(0.0590, prediction.Mean, tolerance: 1e-3);
        Assert.Equal(0.1153, prediction.StandardDeviation, tolerance: 1e-3);
    }

    [Fact]
    public void Predict_WhenScoresAreInSmallerUnits_GivesTheSameAnswerInThem()
    {
        var kilograms = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        var grams = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        foreach (var x in (double[])[0, 0.3, 0.5, 1])
        {
            kilograms.Observe([x], 2 + x * x);
            grams.Observe([x], 1000 * (2 + x * x));
        }

        var expected = kilograms.Predict([0.7]);
        var actual = grams.Predict([0.7]);

        Assert.Equal(1000 * expected.Mean, actual.Mean, tolerance: 0.01);
        Assert.Equal(1000 * expected.StandardDeviation, actual.StandardDeviation, tolerance: 0.01);
    }

    [Fact]
    public void Best_WhenTheCallerChangesTheArrays_KeepsWhatWasTried()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        double[] x = [0.5];
        search.Observe(x, 1);

        x[0] = 0.9;
        search.Best.X[0] = 0.9;

        Assert.Equal([0.5], search.Best.X.ToArray());
    }

    [Fact]
    public void Constructor_WhenTheBoxIsWrong_NamesTheInput()
    {
        AssertError("upper[1] is 5, but must be finite and above lower[1], which is 10", [150, 10], [250, 5]);
        AssertError("upper[0] is NaN", [150], [double.NaN]);
        AssertError("lower[0] is -", [double.NegativeInfinity], [1]);
        AssertError("lower has 2 inputs, but upper has 1", [150, 10], [250]);
        AssertError("At least one input", [], []);
        AssertError("too large for a double", [-1e308], [1e308]);

        static void AssertError(string message, double[] lower, double[] upper)
        {
            var error = Assert.Throws<ArgumentException>(
                () => new BayesianOptimizer(lower, upper, Goal.Maximize, new Random(1)));

            Assert.Contains(message, error.Message);
        }
    }

    [Fact]
    public void Constructor_WhenTheGoalIsUnknown_Throws() =>
        Assert.Throws<ArgumentOutOfRangeException>(
            "goal", () => new BayesianOptimizer([0], [1], (Goal)2, new Random(1)));

    [Fact]
    public void Observe_WhenTheTryIsWrong_NamesTheInput()
    {
        var search = new BayesianOptimizer([150, 10], [250, 60], Goal.Maximize, new Random(1));

        // minutes and degrees the wrong way round
        var swapped = Assert.Throws<ArgumentException>(() => search.Observe([35, 200], 7));
        Assert.Contains("x[0] is 35, but must be from 150 to 250", swapped.Message);

        Assert.Throws<ArgumentException>(() => search.ObserveFailure([200, double.NaN]));
        Assert.Throws<ArgumentException>(() => search.Observe([200], 7));

        var noScore = Assert.Throws<ArgumentOutOfRangeException>(() => search.Observe([200, 35], double.NaN));
        Assert.Contains("ObserveFailure", noScore.Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => search.Observe([200, 35], 1e200));
    }

    [Fact]
    public void Predict_WhenNoTwoScoresDiffer_Throws()
    {
        var search = new BayesianOptimizer([0], [1], Goal.Maximize, new Random(1));
        Assert.Throws<InvalidOperationException>(() => search.Predict([0.5]));

        // 0.1 + 0.2 is 0.30000000000000004, which is equal apart from rounding
        search.Observe([0.5], 0.3);
        search.Observe([0.7], 0.1 + 0.2);
        Assert.Throws<InvalidOperationException>(() => search.Predict([0.5]));

        search.Observe([0.9], 0.4);
        Assert.InRange(search.Predict([0.5]).Mean, 0.25, 0.35);
    }

    private static void Run(BayesianOptimizer search, Func<Vector<double>, double> experiment, int tries)
    {
        for (var i = 0; i < tries; i++)
        {
            var next = search.Suggest().X;
            search.Observe(next, experiment(next));
        }
    }

    /// <summary>The taste of a loaf, which is best at 200 degrees for 35 minutes.</summary>
    private static double Bake(Vector<double> x) =>
        10 - Math.Pow((x[0] - 200) / 20, 2) - Math.Pow((x[1] - 35) / 10, 2);

    private static double Branin(Vector<double> x)
    {
        var valley = x[1] - 5.1 / (4 * Math.PI * Math.PI) * x[0] * x[0] + 5 / Math.PI * x[0] - 6;

        return valley * valley + 10 * (1 - 1 / (8 * Math.PI)) * Math.Cos(x[0]) + 10;
    }
}
