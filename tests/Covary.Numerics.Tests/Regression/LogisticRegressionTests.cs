using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class LogisticRegressionTests
{
    // the last step moves the line by less than 1e-5, and leaves about the square of that
    private const double Tolerance = 1e-8;

    [Fact]
    public void Fit_WhenGivenTwoGroups_FindsTheirSharesAndTheOddsRatio()
    {
        // 14 of 40 recover without a drug and 25 of 40 with it. The curve has a free value for each group, so it gives
        // their shares. The odds are 14 to 26 and 25 to 15, and the slope is the log of (25 / 15) / (14 / 26) = 65 / 21
        var fit = DrugTrial();

        Assert.Equal(0.35, fit.Predict(0), Tolerance);
        Assert.Equal(0.625, fit.Predict(1), Tolerance);
        Assert.Equal(Math.Log(14.0 / 26), fit.Intercept, Tolerance);
        Assert.Equal(Math.Log(65.0 / 21), fit.Slopes[0], Tolerance);

        var expected = 14 * Math.Log(0.35) + 26 * Math.Log(0.65) + 25 * Math.Log(0.625) + 15 * Math.Log(0.375);
        Assert.Equal(expected, fit.LogLikelihood, 1e-12);
    }

    [Fact]
    public void StandardErrorOfSlope_WhenGivenTwoGroups_AgreesWithWoolfsFormula()
    {
        // the log of an odds ratio has variance 1 / a + 1 / b + 1 / c + 1 / d, for the four counts
        var fit = DrugTrial();

        Assert.Equal(Math.Sqrt(1.0 / 14 + 1.0 / 26 + 1.0 / 25 + 1.0 / 15), fit.StandardErrorOfSlope(0), Tolerance);

        // from the same formula with mpmath: the drug multiplies the odds by 1.24 to 7.71
        var slope = fit.ConfidenceIntervalForSlope(0, 0.95);
        Assert.Equal(1.24331678, Math.Exp(slope.Lower), Tolerance);
        Assert.Equal(7.70559765, Math.Exp(slope.Upper), Tolerance);
        Assert.Equal(0.95, slope.Confidence);

        var test = fit.TestSlope(0);
        Assert.Equal(2.42795483, test.Statistic, Tolerance);
        Assert.Equal(0.0151842345, test.PValue, Tolerance);
    }

    [Fact]
    public void StandardErrorOfSlope_WhenTheLastStepIsLong_BelongsToTheAnswer()
    {
        // the last step moves the line by nearly 1e-5, and one step before it the error is 6e-7 smaller
        // expected value from Newton's method with 80 digits, in mpmath
        var fit = LogisticRegression.Fit([1, 2, 3, 4, 5, 6, 7], [false, false, false, true, false, false, true]);

        Assert.Equal(0.581893781548677, fit.StandardErrorOfSlope(0), Tolerance);
    }

    [Fact]
    public void Results_WhenOneNumberGoesIn_AgreeWithManyDigits()
    {
        // expected values from Newton's method with 40 digits, in mpmath
        double[] doses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        bool[] worked = [false, false, true, false, false, true, true, false, true, true];

        var fit = LogisticRegression.Fit(doses, worked);

        Assert.Equal(-2.44128795064, fit.Intercept, Tolerance);
        Assert.Equal(0.44387053648, fit.Slopes[0], Tolerance);
        Assert.Equal(0.298086167431, fit.StandardErrorOfSlope(0), Tolerance);
        Assert.Equal(-5.43336500857, fit.LogLikelihood, 1e-11);

        // the ends are not equally far from the estimate, and both are probabilities
        var interval = fit.ConfidenceIntervalAt(8, 0.95);
        Assert.Equal(0.752068766511, fit.Predict(8), Tolerance);
        Assert.Equal(0.278449866953, interval.Lower, Tolerance);
        Assert.Equal(0.95974821064, interval.Upper, Tolerance);
    }

    [Fact]
    public void Results_WhenThereAreSeveralInputs_AgreeWithManyDigits()
    {
        // expected values from Newton's method with 40 digits, in mpmath
        var x = Matrix<double>.From(
            [[1, 0], [2, 1], [3, 0], [4, 1], [5, 1], [6, 0], [7, 0], [8, 1], [9, 0], [10, 1]]);
        bool[] y = [false, false, false, true, false, false, true, true, true, true];

        var fit = LogisticRegression.Fit(x, y);

        Assert.Equal(-8.0739042677, fit.Intercept, Tolerance);
        AssertClose([1.2508136921, 2.38885792228], fit.Slopes, Tolerance);
        Assert.Equal(2.8753604217, fit.StandardErrorOfSlope(1), Tolerance);
        Assert.Equal(0.406084955562, fit.TestSlope(1).PValue, Tolerance);

        var interval = fit.ConfidenceIntervalAt([6, 1], 0.95);
        Assert.Equal(0.860546424037, fit.Predict([6, 1]), Tolerance);
        Assert.Equal(0.0964309678146, interval.Lower, Tolerance);
        Assert.Equal(0.997205201994, interval.Upper, Tolerance);
    }

    [Fact]
    public void Fit_WhenThereAreNoInputs_GivesTheShareOfTrue()
    {
        var fit = LogisticRegression.Fit(new Matrix<double>(4, 0), [true, false, true, true]);

        Assert.Equal(0.75, fit.Predict([]), 1e-15);
        Assert.Equal(3 * Math.Log(0.75) + Math.Log(0.25), fit.LogLikelihood, 1e-14);
    }

    [Fact]
    public void Fit_WhenXIsATimestamp_KeepsTheDigits()
    {
        const double Start = 1.7e9;
        double[] hours = [0, 1, 2, 3, 4, 5];
        bool[] y = [false, true, false, true, false, true];

        var expected = LogisticRegression.Fit(hours, y);
        var fit = LogisticRegression.Fit(hours.Select(hour => Start + 3600 * hour).ToArray(), y);

        Assert.Equal(expected.Slopes[0], 3600 * fit.Slopes[0], 1e-13);
        Assert.Equal(expected.Predict(2), fit.Predict(Start + 7200), 1e-13);
    }

    // ----- samples that are hard, but have an answer ------

    [Fact]
    public void Fit_WhenTheInputIsVerySkewed_FindsTheAnswer()
    {
        // at x = 167 the curve is so sure that p * (1 - p) rounds to 0. Expected values from mpmath with 40 digits
        double[] x = [7.49, 0.0686, 1.17, 167, 0.775, 0.55, 0.144, 0.00017, 5.14, 0.0194, 0.0936];
        bool[] y = [true, true, true, true, true, true, false, false, true, false, false];

        var fit = LogisticRegression.Fit(x, y);

        Assert.Equal(-2.06745640306, fit.Intercept, Tolerance);
        Assert.Equal(9.95631596052, fit.Slopes[0], Tolerance);
        Assert.Equal(-2.61042008405, fit.LogLikelihood, 1e-11);
    }

    [Fact]
    public void Fit_WhenOneValueIsFarAway_LeavesTheOthersTheirSay()
    {
        // the curve is sure at 800, so with or without that point the answer is the same
        // with this seed, rounding makes the last long step look a little worse than no step
        var random = new Random(239);
        var x = Normal.FromStandardDeviation(0, 1).Sample(random, 200);
        var y = x.Select(value => random.NextDouble() < Probability(value)).ToArray();

        var expected = LogisticRegression.Fit(x, y);
        var fit = LogisticRegression.Fit([.. x, 800], [.. y, true]);

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], Tolerance);
    }

    [Fact]
    public void Fit_WhenThePointsOverlapVeryLittle_FindsTheSteepSlope()
    {
        // 499 false at -1 and 499 true at 1, with a true at -1e-9 and a false at 1e-9 that keep them from separating
        // the pair has p = 0.5 and pulls the slope down by 1e-9. Each of the others pulls it up by 1 / (1 + exp(slope))
        // so 998 / (1 + exp(slope)) = 1e-9. At 1, 1 - p is 1e-12, and as a difference it has only 4 digits
        double[] x = [.. Enumerable.Repeat(-1.0, 499), -1e-9, 1e-9, .. Enumerable.Repeat(1.0, 499)];
        bool[] y = [.. Enumerable.Repeat(false, 499), true, false, .. Enumerable.Repeat(true, 499)];

        var fit = LogisticRegression.Fit(x, y);

        Assert.Equal(Math.Log(998 / 1e-9 - 1), fit.Slopes[0], 1e-6);

        // the variance is 1 / sum(p * (1 - p) * x^2), and that sum is 1e-9 too
        Assert.Equal(1, fit.StandardErrorOfSlope(0) / Math.Sqrt(1e9), 1e-6);
    }

    [Fact]
    public void Fit_WhenTwoInputsAreAlmostEqual_FindsTheSameCurve()
    {
        // only the sum of their slopes is known well
        var random = new Random(1);
        var x = Normal.FromStandardDeviation(0, 1).Sample(random, 60);
        var y = x.Select(value => random.NextDouble() < Probability(value)).ToArray();
        var pairs = Matrix<double>.Create(60, 2, (i, j) => j == 0 ? x[i] : x[i] + 1e-9 * Math.Sin(i));

        var fit = LogisticRegression.Fit(pairs, y);

        // the score equations of maximum likelihood: the probabilities add up to the number of trues, also when each
        // is multiplied by x
        var p = Enumerable.Range(0, 60).Select(i => fit.Predict(pairs.Row(i))).ToArray();
        Assert.Equal(y.Count(value => value), p.Sum(), 1e-5);
        Assert.Equal(x.Where((_, i) => y[i]).Sum(), x.Zip(p, (value, share) => value * share).Sum(), 1e-5);
    }

    [Fact]
    public void Fit_WhenSamplesAreHard_ThrowsForThoseThatAreSeparated()
    {
        // linear programming (scipy.optimize.linprog) found these samples to be separated, and the others not
        int[] separated =
        [
            4, 10, 12, 21, 25, 31, 35, 38, 45, 51, 68, 93, 94, 102, 106, 108, 117, 120, 125, 130, 145, 166, 175, 179,
            183, 198
        ];
        var random = new Random(1);

        var refused = Enumerable.Range(0, 200).Where(sample => Refuses(HardSample(sample % 5, random))).ToArray();

        Assert.Equal(separated, refused);

        static bool Refuses((Matrix<double> X, bool[] Y) sample)
        {
            if (sample.Y.Distinct().Count() == 1) return false;

            try
            {
                LogisticRegression.Fit(sample.X, sample.Y);
                return false;
            }
            catch (CalculationException error)
            {
                Assert.Contains("separates true from false", error.Message);
                return true;
            }
        }
    }

    // ----- no answer ------

    [Fact]
    public void Fit_WhenXSeparatesTrueFromFalse_Throws()
    {
        // a curve that jumps from 0 to 1 between 2 and 3 is certain of every answer, and no slope is steep enough
        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit([1, 2, 3, 4], [false, false, true, true]));

        Assert.StartsWith("Input 0 separates true from false", error.Message);
    }

    [Fact]
    public void Fit_WhenOnlyTwoInputsTogetherSeparate_Throws()
    {
        // true where the first is larger. Neither separates alone: true has 3, 5 and 6, and false has 1, 2 and 4
        var x = Matrix<double>.From([[1, 2], [3, 1], [4, 5], [6, 5], [2, 3], [5, 3]]);

        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit(x, [false, true, false, true, false, true]));

        Assert.Contains("alone or with others", error.Message);
    }

    [Fact]
    public void Fit_WhenEverybodyInAGroupSaysYes_NamesTheGroup()
    {
        // input 1 marks the group, which is the last three. Input 0 says little
        var x = Matrix<double>.From(
            [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [2, 1], [3, 1], [4, 1]]);

        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit(x, [false, false, true, false, true, true, true, true]));

        Assert.StartsWith("Input 1 separates", error.Message);
    }

    [Fact]
    public void Fit_WhenEverybodySaysNoInTheGroupWithoutAColumn_PointsToThatGroup()
    {
        // the first three points are the group that was left out, as one has to be. The columns mark the other two
        var x = Matrix<double>.From([[0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]);
        bool[] y = [false, false, false, true, false, true, false, true, false];

        var error = Assert.Throws<CalculationException>(() => LogisticRegression.Fit(x, y));

        Assert.Contains("merge a category where all agree, which may have no column", error.Message);

        // the advice works: without input 0, its group is merged with the one that was left out
        var merged = LogisticRegression.Fit(x.Column(1), y);
        Assert.Equal(2.0 / 6, merged.Predict(0), Tolerance);
    }

    [Fact]
    public void Fit_WhenOneInputSeparates_NamesItWhateverTheUnits()
    {
        // input 1 says little, in units so small that its slope is large
        var x = Matrix<double>.From([[1, 3e-6], [2, 1e-6], [3, 4e-6], [4, 1e-6], [5, 5e-6], [6, 9e-6]]);

        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit(x, [false, false, false, true, true, true]));

        Assert.StartsWith("Input 0 separates", error.Message);
    }

    [Fact]
    public void Fit_WhenRoundingHidesTheAnswer_DoesNotSpeakOfSeparation()
    {
        // next to 1e10, the other points are one point
        double[] x = [1, 2, 3, 4, 5, 6, 7, 1e10];

        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit(x, [false, true, false, false, true, false, true, true]));

        Assert.StartsWith("No answer was found", error.Message);
    }

    [Fact]
    public void Fit_WhenAnInputIsMadeFromAnother_SaysWhichOne()
    {
        var x = Matrix<double>.From([[1, 3], [2, 5], [3, 7], [4, 9], [5, 11]]);

        var error = Assert.Throws<CalculationException>(
            () => LogisticRegression.Fit(x, [false, true, false, true, true]));

        Assert.Contains("a linear combination of the others", error.Message);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Fit_WhenEveryAnswerIsTheSame_Throws(bool answer)
    {
        var error = Assert.Throws<ArgumentException>(
            "y", () => LogisticRegression.Fit([1, 2, 3], [answer, answer, answer]));

        Assert.Contains($"y is {answer} at every point", error.Message);
    }

    [Fact]
    public void Fit_WhenPointsDoNotFit_Throws()
    {
        Assert.Throws<ArgumentException>("y", () => LogisticRegression.Fit([1, 2, 3], [true, false]));
        Assert.Throws<ArgumentException>("x", () => LogisticRegression.Fit([1, 2], [true, false]));
        Assert.Throws<ArgumentException>("x", () => LogisticRegression.Fit([1, double.NaN, 3], [true, false, true]));
    }

    [Fact]
    public void Questions_WhenTheyDoNotFitTheCurve_Throw()
    {
        var fit = DrugTrial();

        Assert.Throws<ArgumentException>("x", () => fit.Predict([1, 2]));
        Assert.Throws<ArgumentException>("x", () => fit.Predict(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.StandardErrorOfSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.TestSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.ConfidenceIntervalForSlope(-1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => fit.ConfidenceIntervalAt(1, 95));
    }

    [Fact]
    public void Results_WhenSlopesAreChanged_StayThoseOfTheFit()
    {
        var fit = DrugTrial();
        var interval = fit.ConfidenceIntervalForSlope(0, 0.95);

        fit.Slopes[0] = 100;

        Assert.Equal(0.625, fit.Predict(1), Tolerance);
        Assert.Equal(interval, fit.ConfidenceIntervalForSlope(0, 0.95));
    }

    [Fact]
    public void Intervals_WhenRepeatedForManySamples_ContainTheTruthAsOftenAsTheySay()
    {
        // the true line is x, and the second input does not matter
        const int Samples = 1_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var (slopeHits, curveHits, falseAlarms) = (0, 0, 0);
        for (var sample = 0; sample < Samples; sample++)
        {
            var x = Matrix<double>.Create(100, 2, (_, _) => normal.Sample(random));
            var y = Enumerable.Range(0, 100).Select(i => random.NextDouble() < Probability(x[i, 0])).ToArray();
            var fit = LogisticRegression.Fit(x, y);

            var slope = fit.ConfidenceIntervalForSlope(0, 0.9);
            if (slope.Lower <= 1 && 1 <= slope.Upper) slopeHits++;

            var curve = fit.ConfidenceIntervalAt([1, 0], 0.9);
            if (curve.Lower <= Probability(1) && Probability(1) <= curve.Upper) curveHits++;

            if (fit.TestSlope(1).PValue <= 0.1) falseAlarms++;
        }

        AssertShare(0.9, slopeHits, Samples);
        AssertShare(0.9, curveHits, Samples);
        AssertShare(0.1, falseAlarms, Samples);
    }

    private static double Probability(double line) => 1 / (1 + Math.Exp(-line));

    private static LogisticRegression DrugTrial()
    {
        // the first 40 people did not get the drug
        var drug = Enumerable.Range(0, 80).Select(person => person < 40 ? 0.0 : 1).ToArray();
        var recovered = Enumerable.Range(0, 80).Select(person => person is < 14 or (>= 40 and < 65)).ToArray();

        return LogisticRegression.Fit(drug, recovered);
    }

    private static (Matrix<double> X, bool[] Y) HardSample(int kind, Random random)
    {
        var x = HardInputs.Draw(kind, random);
        var y = Enumerable.Range(0, x.Rows).Select(i => random.NextDouble() < Probability(x[i, 0])).ToArray();

        return (x, y);
    }
}
