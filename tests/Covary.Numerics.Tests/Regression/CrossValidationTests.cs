using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Regression;

public class CrossValidationTests
{
    [Fact]
    public void Predict_WhenTheModelIsAMean_GivesTheMeanOfTheOtherPoints()
    {
        // without the 1 the mean is (2 + 6) / 2 = 4, without the 2 it is 3.5, and without the 6 it is 1.5
        double[] x = [0, 1, 2];
        double[] y = [1, 2, 6];

        var predicted = CrossValidation.Predict(x, y, folds: 3, new Random(1), (_, seen) => _ => seen.Average());

        Assert.Equal([4, 3.5, 1.5], predicted);
    }

    [Theory]
    [InlineData(4, 1, 0)]
    [InlineData(10, 1e-3, 0)]
    [InlineData(40, 1e3, 1e6)] // as with a year or a timestamp, x is far from 0
    public void Predict_WhenEachPointOfALineIsLeftOut_AgreesWithTheLeverages(int count, double unit, double start)
    {
        // a point pulls the line towards itself by its leverage h = 1 / n + (x - mean)^2 / sum((x - mean)^2), so
        // without it, its residual grows to residual / (1 - h)
        var random = new Random(count);
        double[] x = [.. Enumerable.Range(0, count).Select(i => start + unit * (i + random.NextDouble()))];
        double[] y = [.. x.Select(value => 3 + 2 * (value - start) / unit + random.NextDouble())];
        var residuals = LinearRegression.Fit(x, y).Residuals;
        var mean = x.Average();
        var squares = x.Sum(value => (value - mean) * (value - mean));

        var predicted = CrossValidation.Predict(
            x, y, folds: count, random, (x, y) => LinearRegression.Fit(x, y).Predict);

        for (var i = 0; i < count; i++)
        {
            var leverage = 1.0 / count + (x[i] - mean) * (x[i] - mean) / squares;
            Assert.Equal(y[i] - residuals[i] / (1 - leverage), predicted[i], tolerance: 1e-8);
        }
    }

    [Fact]
    public void Predict_WhenEachGroupIsLeftOut_AgreesWithScikitLearn()
    {
        // cross_val_predict(LinearRegression(), x, y, groups=groups, cv=LeaveOneGroupOut()) of scikit-learn 1.9.0
        var x = Matrix<double>.From(
            [[1, 200], [2, 100], [4, 500], [7, 300], [8, 800], [11, 400], [13, 900], [14, 600]]);
        double[] y = [3, 1, 4, 1, 5, 9, 2, 6];
        string[] groups = ["a", "a", "b", "b", "c", "c", "d", "d"];

        var predicted = CrossValidation.Predict(
            x, y, groups, folds: 4, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict);

        double[] expected =
        [
            3.36134454, 4.01960784, 2.27796149, 4.77873954, 3.16470588, 3.30588235, 8.33994032, 8.38064791
        ];
        for (var i = 0; i < y.Length; i++) Assert.Equal(expected[i], predicted[i], tolerance: 1e-8);
    }

    [Theory]
    [InlineData(2, 2, new[] { 1, 1 })]
    [InlineData(7, 7, new[] { 1, 1, 1, 1, 1, 1, 1 })]
    [InlineData(10, 3, new[] { 4, 3, 3 })]
    [InlineData(11, 3, new[] { 4, 4, 3 })]
    [InlineData(200, 5, new[] { 40, 40, 40, 40, 40 })]
    public void Predict_WhenThereAreNoGroups_HidesEachPointOnceInFoldsOfEqualSize(int count, int folds, int[] sizes)
    {
        double[] x = [.. Enumerable.Range(0, count)];
        var hidden = new List<int[]>();

        var predicted = CrossValidation.Predict(x, x, folds, new Random(1), (seenX, seenY) =>
        {
            Assert.Equal(seenX, seenY); // each y stays with its x, and in order
            Assert.Equal(seenX.Order(), seenX);
            hidden.Add([.. x.Except(seenX).Select(value => (int)value)]);

            return point => seenX.Contains(point) ? throw new InvalidOperationException("It was seen") : point;
        });

        Assert.Equal(x, predicted);
        Assert.Equal(sizes, hidden.Select(fold => fold.Length).OrderDescending());
        Assert.Equal(Enumerable.Range(0, count), hidden.SelectMany(fold => fold).Order());
    }

    [Fact]
    public void Predict_WhenPointsAreShuffled_PutsAnyTwoInOneFoldEquallyOften()
    {
        // with 4 points in 2 folds, the partner of the first is any of the other 3, so each of them in 1/3 of the runs
        const int Runs = 3_000;
        var random = new Random(1);
        var partners = new int[4];
        for (var run = 0; run < Runs; run++)
        {
            CrossValidation.Predict([0, 1, 2, 3], new double[4], folds: 2, random, (seen, _) =>
            {
                if (!seen.Contains(0)) partners[Enumerable.Range(1, 3).Single(i => !seen.Contains(i))]++;
                return _ => 0;
            });
        }

        for (var i = 1; i < 4; i++) AssertShare(1 / 3.0, partners[i], Runs);
    }

    [Fact]
    public void Predict_WhenGroupsDifferInSize_KeepsThemWholeAndTheFoldsEven()
    {
        // 5 goes first, then 4, and 3 joins the 4. The next 3 joins the 5, and the last the 4 + 3
        string[] groups = [.. "ccbdeaabdacebdeaba".Select(letter => $"{letter}")];
        double[] x = [.. Enumerable.Range(0, groups.Length)];

        for (var seed = 0; seed < 20; seed++)
        {
            var hidden = new List<int>();
            CrossValidation.Predict(x, groups, groups, folds: 2, new Random(seed), (seenX, seenGroups) =>
            {
                hidden.Add(groups.Length - seenX.Length);
                return point => seenGroups.Contains(groups[(int)point])
                    ? throw new InvalidOperationException("Its group was seen")
                    : 0;
            });

            Assert.Equal([8, 10], hidden.Order());
        }
    }

    [Fact]
    public void Predict_WhenGroupsAreOfOneSize_ShufflesThem()
    {
        string[] groups = ["a", "a", "b", "b", "c", "c", "d", "d"];
        double[] x = [0, 0, 1, 1, 2, 2, 3, 3];

        // which group shares a fold with the first one
        var partners = Enumerable.Range(0, 30).Select(seed =>
        {
            var sums = CrossValidation.Predict(
                x, x, groups, folds: 2, new Random(seed), (seen, _) => _ => seen.Sum());
            return 6 - sums[0] / 2;
        });

        Assert.Equal([1, 2, 3], partners.Distinct().Order());
    }

    [Fact]
    public void Predict_WhenNoTwoGroupsHaveOneSize_GivesTheSameFoldsForEverySeed()
    {
        // 4 goes first, then 3, 2 joins the 3 and 1 joins the 4
        string[] groups = [.. "dcbdacdbcd".Select(letter => $"{letter}")];
        double[] x = [.. groups.Select(group => group is "a" or "d" ? 1.0 : 0)];

        for (var seed = 0; seed < 20; seed++)
        {
            var shares = CrossValidation.Predict(
                x, x, groups, folds: 2, new Random(seed), (seen, _) => _ => seen.Average());

            Assert.Equal(x.Select(value => 1 - value), shares);
        }
    }

    [Fact]
    public void Predict_WhenTheSeedIsTheSame_ComparesModelsOnTheSameFolds()
    {
        double[] x = [.. Enumerable.Range(0, 30)];

        double[] Hidden(int seed) =>
            CrossValidation.Predict(x, x, folds: 5, new Random(seed), (seen, _) => _ => seen.Sum());

        Assert.Equal(Hidden(1), Hidden(1));
        Assert.NotEqual(Hidden(1), Hidden(2));
    }

    [Fact]
    public void Predict_WhenThereIsOneInput_AgreesWithAMatrixOfOneColumn()
    {
        double[] x = [1, 2, 4, 7, 8, 11, 12, 15];
        double[] y = [1, 3, 2, 6, 5, 9, 7, 12];
        string[] groups = ["a", "b", "a", "c", "c", "b", "d", "d"];
        var column = Matrix<double>.FromColumns(x);

        Assert.Equal(
            CrossValidation.Predict(column, y, 3, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict),
            CrossValidation.Predict(x, y, 3, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict));
        Assert.Equal(
            CrossValidation.Predict(column, y, groups, 3, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict),
            CrossValidation.Predict(x, y, groups, 3, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict));
    }

    [Fact]
    public void Predict_WhenYIsAVector_TakesItAsDoubles()
    {
        // without the double in Predict<double>, this does not compile
        var y = Vector<double>.From([1, 2, 6]);

        var predicted = CrossValidation.Predict<double>(
            [0, 1, 2], y, folds: 3, new Random(1), (_, seen) => _ => seen.Average());

        Assert.Equal([4, 3.5, 1.5], predicted);
    }

    [Fact]
    public void Predict_WhenTheAnswersAreYesOrNo_PredictsProbabilities()
    {
        // for an input of 0 or 1, the fitted probability is the share of yes among the points with the same input
        // at 0, 3 of 5 are yes: 2 of 4 if one of those is left out, or 3 of 4 without a no. At 1 it is 1 or 2 of 4
        double[] x = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        bool[] y = [true, true, true, false, false, true, true, false, false, false];

        var predicted = CrossValidation.Predict(
            x, y, folds: 10, new Random(1), (x, y) => LogisticRegression.Fit(x, y).Predict);

        double[] expected = [0.5, 0.5, 0.5, 0.75, 0.75, 0.25, 0.25, 0.5, 0.5, 0.5];
        for (var i = 0; i < y.Length; i++) Assert.Equal(expected[i], predicted[i], tolerance: 1e-8);
    }

    [Fact]
    public void Predict_WhenTheFitChangesItsPoints_LeavesThoseOfTheCallerAlone()
    {
        var x = Matrix<double>.FromColumns([1, 2, 3, 4]);
        double[] y = [1, 2, 3, 6];

        var predicted = CrossValidation.Predict(x, y, folds: 4, new Random(1), (seenX, seenY) =>
        {
            var mean = seenY.Average();
            Array.Clear(seenY);
            seenX[0, 0] = 100;

            return _ => mean;
        });

        Assert.Equal([11 / 3.0, 10 / 3.0, 3, 2], predicted);
        Assert.Equal([1, 2, 3, 6], y);
        Assert.Equal([1, 2, 3, 4], x.Column(0).ToArray());
    }

    [Fact]
    public void Predict_WhenTheFitFailsWithoutAFold_SaysHowManyPointsWereLeft()
    {
        // the input varies only because of the last point
        double[] x = [0, 0, 0, 0, 1];

        var error = Assert.Throws<CalculationException>(() => CrossValidation.Predict(
            x, [1.0, 2, 3, 4, 5], folds: 5, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict));

        Assert.Contains("failed on 4 of the 5 points", error.Message);
        Assert.Contains("Input 0 is the same at every point", error.Message);
        Assert.IsType<CalculationException>(error.InnerException);
    }

    [Fact]
    public void Predict_WhenThePointsLeftAreBadArguments_SaysThatTheyAreNotAllOfThem()
    {
        // y has a true, but not without its fold. And a line needs 3 points, where 2 of the 4 are left
        double[] x = [1, 2, 3, 4, 5, 6, 7, 8];
        bool[] y = [false, false, false, true, false, false, false, false];

        var oneAnswer = Assert.Throws<CalculationException>(() => CrossValidation.Predict(
            x, y, folds: 4, new Random(1), (x, y) => LogisticRegression.Fit(x, y).Predict));
        var tooFew = Assert.Throws<CalculationException>(() => CrossValidation.Predict(
            x[..4], x[..4], folds: 2, new Random(1), (x, y) => LinearRegression.Fit(x, y).Predict));

        Assert.Contains("failed on 6 of the 8 points, without those of one fold: y is False", oneAnswer.Message);
        Assert.Contains("failed on 2 of the 4 points, without those of one fold: At least 3", tooFew.Message);
        Assert.IsAssignableFrom<ArgumentException>(oneAnswer.InnerException);
    }

    [Fact]
    public void Predict_WhenTheFitHasAFaultOfItsOwn_LetsItThrough()
    {
        double[] x = [1, 2, 3];

        Assert.Throws<InvalidOperationException>(() => CrossValidation.Predict(
            x, x, folds: 3, new Random(1), (_, _) => throw new InvalidOperationException()));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Predict_WhenAPredictionIsNotFinite_NamesThePoint(double bad)
    {
        double[] x = [5, 6, 7];

        var error = Assert.Throws<CalculationException>(() => CrossValidation.Predict(
            x, x, folds: 3, new Random(1), (_, _) => point => point == 6 ? bad : 0));

        Assert.Contains($"The prediction for point 1 is {bad}", error.Message);
    }

    [Fact]
    public void Predict_WhenArgumentsAreWrong_NamesTheProblem()
    {
        double[] x = [1, 2, 3, 4];
        string[] groups = ["a", "a", "b", "c"];

        AssertThrows("at most the number of points, which is 4", () => Predict(x, x, 1));
        AssertThrows("at most the number of points, which is 4", () => Predict(x, x, 5));
        AssertThrows("at most the number of groups, which is 3", () => PredictGroups(x, x, groups, 4));
        AssertThrows("at most the number of points, which is 0", () => Predict([], [], 2));
        AssertThrows("x has 4 points, but y has 3 values", () => Predict(x, x[1..], 2));
        AssertThrows("x[1] is NaN", () => Predict([1, double.NaN, 3, 4], x, 2));
        AssertThrows("Entry (0, 0) is NaN", () => CrossValidation.Predict(
            Matrix<double>.From([[double.NaN], [1]]), [1.0, 2], 2, new Random(1), (_, _) => _ => 0));

        // the place among all the points, and not among those that a fit is given
        AssertThrows("y[2] is NaN", () => Predict(x, [1, 2, double.NaN, 4], 2));
        AssertThrows("y[2] is NaN", () => PredictGroups(x, [1, 2, double.NaN, 4], groups, 2));

        // groups that were never read must not turn into no groups
        AssertThrows("y has 4 values, but groups has 0", () => PredictGroups(x, x, null, 2));
        AssertThrows("groups[1] is missing", () => PredictGroups(x, x, ["a", "", "b", "c"], 2));
        AssertThrows("'a' and 'A', which differ only in capitals", () => PredictGroups(x, x, ["a", "A", "b", "c"], 2));

        Func<double[], double[], Func<double, double>> none = null!;
        Assert.Throws<ArgumentNullException>("fit", () => CrossValidation.Predict(x, x, 2, new Random(1), none));
        Assert.Throws<ArgumentNullException>("random", () => CrossValidation.Predict(x, x, 2, null!, (_, _) => _ => 0));
        Assert.Throws<ArgumentNullException>(
            "random", () => CrossValidation.Predict(x, x, groups, 2, null!, (_, _) => _ => 0));

        static double[] Predict(double[] x, double[] y, int folds) =>
            CrossValidation.Predict(x, y, folds, new Random(1), (_, _) => _ => 0);

        static double[] PredictGroups(double[] x, double[] y, string[]? groups, int folds) =>
            CrossValidation.Predict(x, y, groups, folds, new Random(1), (_, _) => _ => 0);

        static void AssertThrows(string message, Func<double[]> predict) =>
            Assert.Contains(message, Assert.ThrowsAny<ArgumentException>(predict).Message);
    }
}
