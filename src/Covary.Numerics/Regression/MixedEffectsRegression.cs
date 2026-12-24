using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.Regression.RegressionChecks;
using static Covary.Numerics.Statistics.CategoryNames;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Regression;

/// <summary>
/// A straight line for readings that belong to groups, such as pupils in schools or several readings of each patient.
/// Every group has a line of its own around that of an average group. This is a linear mixed-effects model, also called
/// multilevel or hierarchical, fitted by REML.
/// </summary>
/// <remarks>
/// There is one kind of group. For classes inside schools, pass the largest that shares an input: the schools, if each
/// chose its method of teaching. A category with several levels cannot be tested as one, so use <see cref="TestSlope"/>
/// to compare each with the one left out, and <see cref="MultipleTesting"/>.
/// <para>
/// If groups with a large x also have a large y for another reason, add the mean of x in each group as an input. The
/// slope of x is then the one inside the groups.
/// </para>
/// </remarks>
public sealed class MixedEffectsRegression
{
    private readonly Scaling[] _scalings;
    private readonly Scaling _scalingOfY;

    // a reading in each row: a 1, the inputs and y, both in standard deviations from their mean
    private readonly Matrix<double> _points;
    private readonly string[] _names; // of the groups
    private readonly int[][] _rows; // of each group
    private readonly int[] _varying; // the columns that differ from group to group: the 1, and some inputs

    private readonly GroupLines _lines;
    private readonly GroupLines.Fit _fit;
    private readonly Vector<double>[] _effects; // the height and slopes of each group, measured from the average

    private MixedEffectsRegression(
        Scaling[] scalings,
        Scaling scalingOfY,
        Matrix<double> points,
        Dictionary<string, int[]> groups,
        int[] varying,
        GroupLines lines,
        int degreesOfFreedom)
    {
        _scalings = scalings;
        _scalingOfY = scalingOfY;
        _points = points;
        _names = [.. groups.Keys];
        _rows = [.. groups.Values];
        _varying = varying;
        _lines = lines;
        _fit = lines.MostLikely();
        _effects = [.. Enumerable.Range(0, _names.Length).Select(EffectOf)];

        Slopes = Vector<double>.Create(scalings.Length, SlopeOf);
        Intercept = Predict(new double[scalings.Length]);
        ResidualStandardDeviation = scalingOfY.UndoSpread(Math.Sqrt(_fit.Variance));
        DegreesOfFreedom = degreesOfFreedom;

        Residuals = new Vector<double>(points.Rows);
        for (var group = 0; group < _rows.Length; group++)
        {
            foreach (var i in _rows[group])
            {
                var point = Vector<double>.From(points.Row(i)[..^1]);
                Residuals[i] = scalingOfY.UndoSpread(
                    points[i, points.Columns - 1] - LineAt(point) - EffectAt(point, group));
            }
        }
    }

    /// <summary>The value of the line of an average group where every input is 0.</summary>
    public double Intercept { get; }

    /// <summary>How much y changes in an average group when one input goes up by 1 and the others stay.</summary>
    public Vector<double> Slopes { get; }

    /// <summary>How far each y is above the line of its own group, in the order they were given.</summary>
    public Vector<double> Residuals { get; }

    /// <summary>An estimate of the standard deviation of the noise around the line of a group.</summary>
    public double ResidualStandardDeviation { get; }

    /// <summary>
    /// The number of groups less one, and less one more for each slope that varies and each input that never changes
    /// inside a group. If each group has very few readings, it can be lower.
    /// </summary>
    /// <remarks>
    /// The evidence is the groups and not the readings, so every interval, and the test of a slope, uses this. With
    /// fewer than six groups the intervals are wide.
    /// </remarks>
    public int DegreesOfFreedom { get; }

    /// <summary>The names of the groups, in the order of their first readings.</summary>
    public string[] Groups => [.. _names];

    /// <summary>Fits a line to readings with one input. See the other Fit for several.</summary>
    /// <inheritdoc cref="Fit(Matrix{double}, ReadOnlySpan{double}, ReadOnlySpan{string}, ReadOnlySpan{int})" />
    public static MixedEffectsRegression Fit(
        ReadOnlySpan<double> x, ReadOnlySpan<double> y, ReadOnlySpan<string> groups, ReadOnlySpan<int> varyingSlopes)
    {
        CheckFinite(x, nameof(x));

        return Fit(Matrix<double>.FromColumns(x.ToArray()), y, groups, varyingSlopes);
    }

    /// <summary>
    /// Fits a line to readings with several inputs, with one row in x for each reading and one column for each input.
    /// </summary>
    /// <param name="x">
    /// Where each reading was made. To see only how much the groups differ, without an input, pass
    /// new Matrix&lt;double&gt;(n, 0).
    /// </param>
    /// <param name="y">What was measured there, in the same order as x.</param>
    /// <param name="groups">
    /// The name of the group of each reading. Two groups need two names: classes called "1" in every school are one.
    /// </param>
    /// <param name="varyingSlopes">
    /// The inputs that may count more in one group than in another, counted from 0. [] says that no slope differs. If
    /// one does, intervals are then far too narrow, so ask <see cref="TestVaryingSlopes"/>.
    /// </param>
    /// <remarks>
    /// It takes three groups, and one more for each slope that varies and each input that never changes inside a group.
    /// Five or more is better.
    /// <para>
    /// An input whose slope varies should change inside most groups. Where it did in only 3 of 10, a 95% interval held
    /// the true slope 75 to 90% of the time. Each slope that varies also makes the fit about five times slower.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// An input does not vary, or is a linear combination of the others, or nearly. Or the readings do not scatter
    /// around the lines of their groups, or the search for how the groups differ does not end.
    /// </exception>
    public static MixedEffectsRegression Fit(
        Matrix<double> x, ReadOnlySpan<double> y, ReadOnlySpan<string> groups, ReadOnlySpan<int> varyingSlopes)
    {
        CheckSameCount(x, y);
        CheckFinite(x, nameof(x));
        CheckFinite(y, nameof(y));
        CheckGroups(groups, y);

        var rows = groups.ToArray().Index()
            .GroupBy(reading => reading.Item, reading => reading.Index)
            .ToDictionary(group => group.Key, group => group.ToArray());
        CheckNoneAlike(rows.Keys, nameof(groups), nameof(groups));

        var fixedInputs = Enumerable.Range(0, x.Columns).Where(j => NeverChangesInside(rows.Values, x, j)).ToArray();
        CheckVaryingSlopes(varyingSlopes, x.Columns, fixedInputs);
        CheckIndependent(x);

        var needed = 3 + varyingSlopes.Length + fixedInputs.Length;
        if (rows.Count < needed)
            throw new ArgumentException(
                $"There are {rows.Count} groups, but at least {needed} are required: three, and one more for each " +
                "slope that varies and each input that never changes inside a group", nameof(groups));

        // measured in standard deviations from the mean, all numbers have the same size, whatever their units are
        var scalings = Enumerable.Range(0, x.Columns).Select(j => Scaling.Fit(x.Column(j))).ToArray();
        var scalingOfY = Scaling.Fit(y);
        var scaledY = scalingOfY.Apply(y);
        var points = Matrix<double>.Create(x.Rows, x.Columns + 2, (i, j) =>
            j == 0 ? 1 : j <= x.Columns ? scalings[j - 1].Apply(x[i, j - 1]) : scaledY[i]);

        int[] varying = [0, .. varyingSlopes.ToArray().Select(input => input + 1)];
        var lines = new GroupLines(points, [.. rows.Values], varying);
        if (lines.DegreesOfFreedom == 0)
            throw new ArgumentException(
                "The groups have too few readings to tell the noise from how the groups differ. Let fewer slopes " +
                "vary, or with one reading in each group, use LinearRegression", nameof(groups));
        CheckNoise(lines, scalingOfY, y);

        return new MixedEffectsRegression(
            scalings,
            scalingOfY,
            points,
            rows,
            varying,
            lines,
            Math.Min(rows.Count - 1 - varyingSlopes.Length - fixedInputs.Length, lines.DegreesOfFreedom));
    }

    /// <summary>The value at x of the line of an average group, which is also the best guess for a new group.</summary>
    /// <remarks>Far from the readings it is a guess, because nothing there shows that it stays straight.</remarks>
    public double Predict(double x) => Predict([x]);

    /// <inheritdoc cref="Predict(double)" />
    public double Predict(ReadOnlySpan<double> x) => _scalingOfY.Undo(LineAt(PointAt(x)));

    /// <summary>
    /// The value at x of the line of one of the groups. How far that is above an average group is
    /// Predict(x, group) - Predict(x).
    /// </summary>
    /// <remarks>
    /// The line is between that of the group's own readings and that of an average group, closer to the average if the
    /// group has few readings. On average that is closer to the truth than the group's own readings are.
    /// </remarks>
    /// <exception cref="ArgumentException">There is no such group. For a new one, leave the group out.</exception>
    public double Predict(double x, string group) => Predict([x], group);

    /// <inheritdoc cref="Predict(double, string)" />
    public double Predict(ReadOnlySpan<double> x, string group)
    {
        var point = PointAt(x);

        return _scalingOfY.Undo(LineAt(point) + EffectAt(point, NumberOf(group)));
    }

    /// <summary>
    /// How far apart the groups are: the standard deviation of their lines at x. It is the same at every x if no slope
    /// varies.
    /// </summary>
    /// <remarks>With few groups 0 is common, and does not show that the groups are the same.</remarks>
    public double GroupStandardDeviationAt(double x) => GroupStandardDeviationAt([x]);

    /// <inheritdoc cref="GroupStandardDeviationAt(double)" />
    public double GroupStandardDeviationAt(ReadOnlySpan<double> x)
    {
        // height + slope * x varies by var(height) + 2 * x * cov(height, slope) + x^2 * var(slope)
        return _scalingOfY.UndoSpread(Math.Sqrt(_fit.Variance) * SpreadAt(PointAt(x)).Norm);
    }

    // ----- how sure we are of the line ------

    /// <summary>
    /// How far the slope of an input is likely to be from that of all groups there could be: the standard deviation it
    /// would have if we could draw the groups and the noise again many times. Inputs are counted from 0.
    /// </summary>
    public double StandardErrorOfSlope(int input)
    {
        CheckInput(input, Slopes.Length);

        var onlyThisSlope = Vector<double>.Create(Slopes.Length + 1, j => j == input + 1 ? 1 : 0);

        return InUnits(Math.Sqrt(_fit.Variance * _fit.Qr.Leverage(onlyThisSlope)), input);
    }

    /// <summary>
    /// A confidence interval for the slope of an input in all groups there could be. Inputs are counted from 0.
    /// </summary>
    public ConfidenceInterval ConfidenceIntervalForSlope(int input, double confidence) =>
        ConfidenceInterval.Around(SlopeOf(input), StandardErrorOfSlope(input), DegreesOfFreedom, confidence);

    /// <summary>
    /// Student's t-test of whether an input matters while the others stay in: the null hypothesis is that its slope is
    /// 0 in an average group. Inputs are counted from 0.
    /// </summary>
    public HypothesisTestResult<StudentT> TestSlope(int input) =>
        HypothesisTest.TwoSidedT(SlopeOf(input) / StandardErrorOfSlope(input), DegreesOfFreedom);

    /// <summary>
    /// Tests whether the groups differ at all: the null hypothesis is that one line fits all of them, in height and in
    /// the slopes that you let vary.
    /// </summary>
    /// <returns>F, which is near 1 if the groups do not differ, and its p-value.</returns>
    public HypothesisTestResult<FisherF> TestGroups()
    {
        var oneLine = new GroupLines(_points, [[.. _rows.SelectMany(rows => rows)]], [0]);

        return Compare(oneLine, _lines);
    }

    /// <summary>
    /// Tests whether an input counts more in one group than in another: the null hypothesis is that its slope is the
    /// same in all of them. Inputs are counted from 0. You can ask for any input, also for one that you did not let
    /// vary.
    /// </summary>
    /// <returns>F, which is near 1 if the slopes do not differ, and its p-value.</returns>
    /// <remarks>
    /// If the p-value is small, let the slope vary. A large one does not show that the slopes are the same, so with few
    /// groups let it vary if you think that it may.
    /// </remarks>
    /// <exception cref="ArgumentException">The input is the same for every reading of a group.</exception>
    /// <exception cref="CalculationException">Too few groups have enough readings to show a slope.</exception>
    public HypothesisTestResult<FisherF> TestVaryingSlopes(int input)
    {
        CheckInput(input, _scalings.Length);
        if (NeverChangesInside(_rows, _points, input + 1)) throw CannotVary(input, nameof(input));

        int[] others = [.. _varying.Where(column => column != input + 1)];
        var oneSlope = new GroupLines(_points, _rows, others);
        var ownSlopes = new GroupLines(_points, _rows, [.. others, input + 1]);
        if (ownSlopes.DegreesOfFreedom == 0 || ownSlopes.DegreesOfFreedom == oneSlope.DegreesOfFreedom)
            throw new CalculationException(
                $"Too few groups have enough readings to show a slope of their own for input {input}");

        return Compare(oneSlope, ownSlopes);
    }

    /// <summary>The F test of whether lines that differ more between groups explain more than noise would.</summary>
    private static HypothesisTestResult<FisherF> Compare(GroupLines alike, GroupLines different)
    {
        // if the lines are alike, whatever the extra heights and slopes explain is noise, so it has the same variance
        // for each of them as what is left at the end has for each degree of freedom
        var extra = alike.DegreesOfFreedom - different.DegreesOfFreedom;
        var explained = (alike.SquaredMisses - different.SquaredMisses) / extra;
        var noise = different.SquaredMisses / different.DegreesOfFreedom;

        return HypothesisTest.AboveF(explained / noise, new FisherF(extra, different.DegreesOfFreedom));
    }

    /// <summary>
    /// The range where one new y at x falls with this probability, such as 0.95, for a group that was not measured yet.
    /// </summary>
    public PredictionInterval PredictionIntervalAt(double x, double probability) =>
        PredictionIntervalAt([x], probability);

    /// <inheritdoc cref="PredictionIntervalAt(double, double)" />
    public PredictionInterval PredictionIntervalAt(ReadOnlySpan<double> x, double probability)
    {
        // it misses for three reasons that are independent, so their variances add: its own noise, how far its group
        // is from the average, and the error of the line of an average group
        var point = PointAt(x);

        return IntervalAround(
            LineAt(point), 1 + SpreadAt(point).SquaredNorm + _fit.Qr.Leverage(point), probability);
    }

    /// <summary>
    /// The range where the next y at x falls with this probability, such as 0.95, for one of the groups.
    /// </summary>
    /// <inheritdoc cref="Predict(double, string)" path="/exception" />
    public PredictionInterval PredictionIntervalAt(double x, string group, double probability) =>
        PredictionIntervalAt([x], group, probability);

    /// <inheritdoc cref="PredictionIntervalAt(double, string, double)" />
    public PredictionInterval PredictionIntervalAt(ReadOnlySpan<double> x, string group, double probability)
    {
        var point = PointAt(x);
        var number = NumberOf(group);
        var sum = _fit.Sums[number];

        // the effect of the group at x is weights * miss, as in EffectOf, with its U * s * V^T
        // along V its variance is c^2, and the readings of the group explain s^2 / (1 + s^2) of that. What is not
        // along V does not show in the readings at all
        var varied = SpreadAt(point);
        var c = sum.RightVectors.Transpose() * varied;
        var weights = sum.LeftVectors * Shrink(c, sum.Values);
        var unexplained = (varied - sum.RightVectors * c).SquaredNorm
            + c.ToArray().Zip(sum.Values.ToArray(), (part, s) => part * part / (1 + s * s)).Sum();

        // the miss contains the line of an average group as well, so part of the error of that line cancels
        var inputs = point.Length;
        var used = Vector<double>.Create(inputs, j => weights.Dot(_lines.Lines[number].Values.Column(j)));

        return IntervalAround(
            LineAt(point) + EffectAt(point, number),
            1 + unexplained + _fit.Qr.Leverage(point - used),
            probability);
    }

    /// <summary>Takes y in standard deviations from its mean, and the variance in units of that of the noise.</summary>
    private PredictionInterval IntervalAround(double y, double variance, double probability)
    {
        CheckInsideZeroToOne(probability, nameof(probability));
        var interval = ConfidenceInterval.Around(
            y, Math.Sqrt(_fit.Variance * variance), DegreesOfFreedom, probability);

        return new PredictionInterval(
            _scalingOfY.Undo(interval.Lower), _scalingOfY.Undo(interval.Upper), probability);
    }

    // from the fit, because the caller may change Slopes
    private double SlopeOf(int input)
    {
        CheckInput(input, _scalings.Length);

        return InUnits(_fit.Coefficients[input + 1], input);
    }

    // the fit has a slope in standard deviations of y for one of x
    private double InUnits(double slope, int input) => _scalingOfY.UndoSpread(slope) / _scalings[input].Scale;

    // ----- the lines ------

    /// <summary>A 1, and the inputs in standard deviations from their mean.</summary>
    private Vector<double> PointAt(ReadOnlySpan<double> x)
    {
        CheckInputCount(x, _scalings.Length);
        CheckFinite(x, nameof(x));

        var point = new Vector<double>(x.Length + 1) { [0] = 1 };
        for (var j = 0; j < x.Length; j++)
        {
            point[j + 1] = _scalings[j].Apply(x[j]);
        }

        return point;
    }

    /// <summary>The line of an average group, in standard deviations of y from its mean.</summary>
    private double LineAt(Vector<double> point) => _fit.Coefficients.Dot(point);

    /// <summary>How far the line of a group is above that of an average one.</summary>
    private double EffectAt(Vector<double> point, int group) => _effects[group].Dot(VaryingPart(point));

    private Vector<double> VaryingPart(Vector<double> point) =>
        Vector<double>.Create(_varying.Length, k => point[_varying[k]]);

    /// <summary>The variance of the lines of the groups at a point is the square of the length of this.</summary>
    private Vector<double> SpreadAt(Vector<double> point) => _fit.Root.Transpose() * VaryingPart(point);

    private int NumberOf(string group)
    {
        ArgumentNullException.ThrowIfNull(group);
        var number = Array.IndexOf(_names, group);

        return number >= 0
            ? number
            : throw new ArgumentException(
                $"There is no group '{group}'. For a new one, leave the group out", nameof(group));
    }

    /// <summary>The likely height and slopes of a group, measured from an average one.</summary>
    private Vector<double> EffectOf(int group)
    {
        // the place of its own line, T * (height, slopes), misses that of an average group by effect and noise together
        // the effect varies with that miss by root * (T * root)^T, and the miss itself by S, so the best guess of the
        // effect is root * (T * root)^T * S^-1 * miss
        // with T * root = U * s * V^T and S = U * (1 + s^2) * U^T, that is root * V * s / (1 + s^2) * U^T * miss
        // for one height each that is n * ratio / (1 + n * ratio) of the way from the average to the mean of the group:
        // with a ratio of 0.75, a group of 4 goes 3/4 of the way, and one of 400 goes 300/301
        var line = _lines.Lines[group];
        var inputs = _scalings.Length + 1;
        var miss = Vector<double>.Create(line.Values.Rows, k =>
            line.Values[k, inputs] - Vector<double>.From(line.Values.Row(k)[..inputs]).Dot(_fit.Coefficients));

        var sum = _fit.Sums[group];

        return _fit.Root * (sum.RightVectors * Shrink(sum.LeftVectors.Transpose() * miss, sum.Values));
    }

    /// <summary>Multiplies each value by s / (1 + s^2).</summary>
    private static Vector<double> Shrink(Vector<double> values, Vector<double> s) =>
        Vector<double>.Create(values.Length, k => values[k] * s[k] / (1 + s[k] * s[k]));

    // ----- checks ------

    private static void CheckGroups(ReadOnlySpan<string> groups, ReadOnlySpan<double> y)
    {
        if (groups.Length != y.Length)
            throw new ArgumentException(
                $"y has {y.Length} values, but groups has {groups.Length}. Give one for each reading", nameof(groups));

        for (var i = 0; i < groups.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(groups[i]))
                throw new ArgumentException($"groups[{i}] is missing", nameof(groups));
        }
    }

    private static void CheckVaryingSlopes(ReadOnlySpan<int> varyingSlopes, int inputs, int[] fixedInputs)
    {
        for (var k = 0; k < varyingSlopes.Length; k++)
        {
            var input = varyingSlopes[k];
            if (input < 0 || input >= inputs)
                throw new ArgumentException(
                    $"varyingSlopes[{k}] is {input}, but the number of inputs is {inputs}, and the first is input 0",
                    nameof(varyingSlopes));
            if (varyingSlopes[..k].Contains(input))
                throw new ArgumentException($"varyingSlopes has input {input} twice", nameof(varyingSlopes));
            if (fixedInputs.Contains(input)) throw CannotVary(input, nameof(varyingSlopes));
        }
    }

    private static ArgumentException CannotVary(int input, string name) => new(
        $"Input {input} is the same for every reading of a group, so no group shows a slope for it", name);

    /// <summary>Whether a column is the same for all the readings of a group, in every group.</summary>
    private static bool NeverChangesInside(IEnumerable<int[]> groups, Matrix<double> x, int column) =>
        groups.Select(rows => rows.Select(i => x[i, column]).ToArray()).All(values =>
            Rounding.IsOnlyRounding(values.Max() - values.Min(), values.Max(Math.Abs)));

    /// <summary>Checks that the readings miss the lines of their own groups by more than the rounding of y.</summary>
    private static void CheckNoise(GroupLines lines, Scaling scalingOfY, ReadOnlySpan<double> y)
    {
        var noise = scalingOfY.UndoSpread(Math.Sqrt(lines.SquaredMisses / lines.DegreesOfFreedom));
        if (Rounding.IsOnlyRounding(noise, y.ToArray().Max(Math.Abs)))
            throw new CalculationException(
                "Every reading is on the line of its group, to within rounding, so there is no noise to compare with");
    }
}
