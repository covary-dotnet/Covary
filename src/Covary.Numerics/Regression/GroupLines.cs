using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Regression;

/// <summary>
/// The search behind <see cref="MixedEffectsRegression"/>. First every group gets a line of its own, with its own
/// height, and its own slope for the varying inputs. Then it looks for how far those lines are likely to differ.
/// </summary>
/// <remarks>
/// A row of points is one reading: a 1, then the inputs, then y. All but the 1 are in standard deviations from their
/// mean.
/// </remarks>
internal sealed class GroupLines
{
    // in deviations of the noise. From 0 every direction looks the same, so a search starts a little above it
    private const double SmallestStep = 0.1;

    private readonly Matrix<double> _basis; // of the heights and slopes, with one combination of them in each column
    private readonly bool _isDependent; // one varying column is a combination of the others, or nearly
    private readonly Matrix<double>[] _places; // of those combinations, along the directions of each group's own line
    private readonly Matrix<double> _rest;
    private readonly int _readings;

    /// <param name="points">The readings, one in each row.</param>
    /// <param name="groups">The rows of each group.</param>
    /// <param name="varying">The columns that differ from group to group: the 1, and perhaps some inputs.</param>
    public GroupLines(Matrix<double> points, int[][] groups, int[] varying)
    {
        // a reading is its place on the line of its own group, plus a rest that says nothing about how groups differ
        Lines = [.. groups.Select(rows => Rows(points, rows)).Select(group => Project(Columns(group, varying), group))];
        var rest = Stack(Lines.Select(line => line.Rest));
        _readings = points.Rows;

        // if two inputs are nearly the same, a step that suits their sum is far too short for their difference
        // so search along combinations of the varying columns that are orthogonal and as long as a column of ones:
        // with columns = U * S * V^T, those are root(n) * U = columns * (V * S^-1 * root(n))
        var all = Svd<double>.Factorize(Columns(points, varying));
        _basis = Matrix<double>.Create(varying.Length, varying.Length, (j, k) =>
            all.RightVectors[j, k] * Math.Sqrt(points.Rows) / all.Values[k]);
        _places = [.. Lines.Select(line => line.Columns * _basis)];

        // Project takes a difference between columns below 1e-12 for rounding, and in one group it can be much smaller
        // than over all readings
        _isDependent = all.Values[^1] < 1e-10 * Math.Sqrt(points.Rows);

        // the slope of the other inputs is the same in every group, so take their part away as well. What y still has
        // left is noise
        var inputs = Enumerable.Range(1, points.Columns - 2).ToArray();
        var common = Project(Columns(rest, inputs), Columns(rest, [points.Columns - 1]));
        SquaredMisses = common.Rest.Column(0).SquaredNorm;
        DegreesOfFreedom = points.Rows - Lines.Sum(line => line.Values.Rows) - common.Values.Rows;

        // least squares only needs the lengths and angles of the columns, so a few rows can stand for them all:
        // with rest = U * S * V^T, those are the rows of S * V^T
        var svd = Svd<double>.Factorize(rest);
        _rest = Matrix<double>.Create(
            svd.Values.Length, rest.Columns, (k, j) => svd.Values[k] * svd.RightVectors[j, k]);
    }

    /// <summary>The line of each group.</summary>
    public Projection[] Lines { get; }

    /// <summary>The sum of the squares of what every group's own line misses its readings by.</summary>
    public double SquaredMisses { get; }

    /// <summary>The number of readings, less one for each height and slope that was fitted to them.</summary>
    public int DegreesOfFreedom { get; }

    /// <summary>
    /// The line of an average group, for the most likely covariance of the heights and slopes of the groups.
    /// </summary>
    /// <exception cref="CalculationException">
    /// Varying columns are nearly dependent, or the search does not end, or rounding spoils it.
    /// </exception>
    public Fit MostLikely()
    {
        if (_isDependent)
            throw new CalculationException(
                "The inputs whose slopes vary are nearly the same, or one is nearly a linear combination of the " +
                "others, so rounding hides how each slope differs. Let fewer slopes vary, or leave out an input");

        var size = Lines[0].Columns.Columns;
        var identity = Matrix<double>.Identity(size);

        // start as if heights and slopes varied alike, by one ratio of the variance between groups to that of the noise
        // a search only goes downhill, and there can be several lowest points, so look at the powers of 2 from 1e-6 to
        // 1e30 first. Noise below 1e-15 of y is only rounding, so no ratio is larger than that
        double AtPower(double k) => CriterionAt(Math.Pow(2, k / 2) * identity); // 2^k is a variance, so take its root
        var trials = Enumerable.Range(-20, 121).Select(k => (Power: k, Criterion: AtPower(k))).ToArray();
        var deviations = trials
            .Where((trial, i) => (i == 0 || trial.Criterion < trials[i - 1].Criterion)
                && (i == trials.Length - 1 || trial.Criterion <= trials[i + 1].Criterion))
            .Select(low => Math.Pow(2, Minimum.Between(AtPower, low.Power - 1, low.Power + 1).Position / 2))
            .Prepend(0)
            .ToArray();

        // with one height each, that is all there is to find
        var best = deviations.MinBy(deviation => CriterionAt(deviation * identity));
        if (size == 1) return FitAt(best * identity);

        // a rough search shows which lowest point is the best, and only that one needs all its digits
        var rough = deviations.Select(deviation => deviation * identity)
            .Concat(LinesThroughOnePoint(size, Math.Max(best, SmallestStep)))
            .Select(ImproveRoughly)
            .MinBy(CriterionAt)!;

        var (found, hasEnded) = Improve(rough, tolerance: 1e-6, maxIterations: 500 * size * size);
        if (!hasEnded)
            throw new CalculationException(
                "The search for how the groups differ did not end. Let fewer slopes vary, or leave out an input " +
                "that is nearly the same as another");

        return FitAt(found);

        Fit FitAt(Matrix<double> root) => TryFit(root) ?? throw new CalculationException(
            "Rounding hides how the groups differ. Leave out inputs that are nearly the same");
    }

    /// <summary>Places to start the search from, where the lines of all groups meet in one point.</summary>
    private IEnumerable<Matrix<double>> LinesThroughOnePoint(int size, double deviation)
    {
        // if all lines meet, a height and a slope are cos(angle) and sin(angle) times one number for each group
        // a few small groups can make that likely, but only for a narrow range of angles. So make a map of angles, half
        // way round, and sizes, from 1/4 to 16 times the deviation, and start wherever it is lower than its neighbours
        const int angles = 16;
        const int sizes = 7;
        foreach (var second in Enumerable.Range(1, size - 1))
        {
            foreach (var first in Enumerable.Range(0, second))
            {
                Matrix<double> RootAt(int angle, int power) => new(size, size)
                {
                    [first, first] = deviation * Math.Pow(2, power - 2) * Math.Cos(angle * Math.PI / angles),
                    [second, first] = deviation * Math.Pow(2, power - 2) * Math.Sin(angle * Math.PI / angles)
                };

                var map = Matrix<double>.Create(angles, sizes, (angle, power) =>
                    CriterionAt(RootAt(angle, power)));

                for (var angle = 0; angle < angles; angle++)
                {
                    for (var power = 0; power < sizes; power++)
                    {
                        var here = map[angle, power];
                        if (here <= map[(angle + 1) % angles, power]
                            && here <= map[(angle + angles - 1) % angles, power]
                            && (power == 0 || here <= map[angle, power - 1])
                            && (power == sizes - 1 || here <= map[angle, power + 1]))
                            yield return RootAt(angle, power);
                    }
                }
            }
        }
    }

    /// <summary>Goes downhill in short searches, to about 1% of the units there.</summary>
    private Matrix<double> ImproveRoughly(Matrix<double> root)
    {
        // the units of a search come from where it starts, so keep each short, with 50 steps for each row of the root,
        // and take new units from what it found. Stop when a search gains less than 0.01 in -2 * log likelihood, which
        // makes the covariance only 0.5% more likely
        while (true)
        {
            var (found, _) = Improve(root, tolerance: 1e-2, maxIterations: 50 * root.Rows);
            var gain = CriterionAt(root) - CriterionAt(found);
            root = found;
            if (gain < 0.01) return root;
        }
    }

    /// <summary>Goes downhill from root * root^T to a more likely covariance of the heights and slopes.</summary>
    private (Matrix<double> Root, bool HasEnded) Improve(
        Matrix<double> root, double tolerance, int maxIterations)
    {
        // if all lines nearly meet at x = 2, every height is close to -2 * slope, and the lowest point is at the bottom
        // of a long and narrow valley. So measure along the axes of the spread, U * s^2 * U^T, in units of its
        // deviations s there. In those units the valley is about as wide as it is long
        var size = root.Rows;
        var spread = Svd<double>.Factorize(root);
        var units = Matrix<double>.Create(size, size, (i, k) =>
            spread.LeftVectors[i, k] * Math.Max(spread.Values[k], SmallestStep));

        // L * L^T is a covariance for any lower triangular L, so search for the entries of L, row by row, from L = I
        Matrix<double> RootFrom(Vector<double> entries) => units * Matrix<double>.Create(
            size, size, (i, j) => j <= i ? entries[i * (i + 1) / 2 + j] : 0);

        var start = Enumerable.Range(0, size)
            .SelectMany(i => Enumerable.Range(0, i + 1).Select(j => i == j ? 1.0 : 0));
        var found = new NelderMead<double>(initialStep: 0.1, tolerance, maxIterations)
            .Minimize(entries => CriterionAt(RootFrom(entries)), [.. start]);

        return (RootFrom(found.Position), found.Reason == TerminationReason.Converged);
    }

    /// <summary>Lower is more likely.</summary>
    private double CriterionAt(Matrix<double> root) => TryFit(root)?.Criterion ?? double.MaxValue;

    /// <summary>
    /// The line of an average group, if the lines of the groups differ with the covariance root * root^T along the
    /// basis. Null if rounding makes it unusable.
    /// </summary>
    private Fit? TryFit(Matrix<double> root)
    {
        // a line from many readings is more certain than one from few, but not more than groups differ
        // for one height each, a group of n is one row: its mean, times root(n / (1 + n * ratio))
        // with a ratio of 0.75, a group of 4 has the weight of 1 reading, one of 400 that of 1.33, and none has more
        //
        // in general the place of a line, T * (height, slopes), varies by S = I + T * root * (T * root)^T, where the
        // I is noise. With T * root = U * s * V^T, S is U * (1 + s^2) * U^T. So along the columns of U the rows are
        // independent, and dividing by root(1 + s^2) gives them the variance of the noise again
        // S itself is not used, because it loses the 1 beside an s^2 of 1e16, where groups differ by 1e8 * noise
        var svds = _places.Select(place => Svd<double>.Factorize(place * root)).ToArray();
        var independent = Lines.Zip(svds, (line, svd) => (svd.LeftVectors.Transpose() * line.Values)
            .ScaleRows([.. VariancesOf(svd).Select(variance => 1 / Math.Sqrt(variance))]));

        // now it is plain least squares
        var rows = Stack([_rest, .. independent]);
        var x = Columns(rows, [.. Enumerable.Range(0, rows.Columns - 1)]);
        var y = rows.Column(rows.Columns - 1);
        if (Qr<double>.TryFactorize(x, out _) is not { } qr) return null;

        var coefficients = qr.SolveClosest(y);
        var squaredMisses = (y - x * coefficients).SquaredNorm;
        var degreesOfFreedom = _readings - x.Columns;

        // -2 * log likelihood, without its constants. This is REML: the determinant of X^T * X and N - p count what
        // the line has used up, as n - 1 does in the sample variance. Without them the spread comes out too small
        var criterion = svds.Sum(svd => VariancesOf(svd).Sum(Math.Log))
            + qr.LogDeterminantOfSquare()
            + degreesOfFreedom * Math.Log(squaredMisses);

        return new Fit(criterion, _basis * root, svds, qr, coefficients, squaredMisses / degreesOfFreedom);
    }

    /// <summary>1 + s^2 for each s: how the place of a line varies along each column of U, with its noise.</summary>
    private static IEnumerable<double> VariancesOf(Svd<double> svd) => svd.Values.ToArray().Select(s => 1 + s * s);

    /// <summary>
    /// Splits values into the part that some combination of the columns gives, and the rest. The part is measured along
    /// orthonormal directions, one for each column that adds something.
    /// </summary>
    private static Projection Project(Matrix<double> columns, Matrix<double> values)
    {
        // columns = U * S * V^T, so U has the directions, and S * V^T says how far each column goes along them
        // for a column of n ones, that is one direction and root(n), and the values give root(n) * mean
        // the columns are in standard deviations, so below 1e-12 there is only rounding
        var svd = Svd<double>.Factorize(columns);
        var kept = svd.Values.ToArray().Count(value => value > 1e-12 * Math.Sqrt(columns.Rows));
        var directions = Matrix<double>.Create(kept, columns.Rows, (k, i) => svd.LeftVectors[i, k]);
        var along = directions * values;

        return new Projection(
            Matrix<double>.Create(kept, columns.Columns, (k, j) => svd.Values[k] * svd.RightVectors[j, k]),
            along,
            values - directions.Transpose() * along);
    }

    private static Matrix<double> Rows(Matrix<double> matrix, int[] rows) =>
        Matrix<double>.From([.. rows.Select(i => matrix.Row(i).ToArray())]);

    private static Matrix<double> Columns(Matrix<double> matrix, int[] columns) =>
        Matrix<double>.Create(matrix.Rows, columns.Length, (i, j) => matrix[i, columns[j]]);

    private static Matrix<double> Stack(IEnumerable<Matrix<double>> parts) =>
        Matrix<double>.From([.. parts.SelectMany(part =>
            Enumerable.Range(0, part.Rows).Select(i => part.Row(i).ToArray()))]);

    /// <summary>Some columns and values along the same directions, and what is left of the values.</summary>
    internal sealed record Projection(Matrix<double> Columns, Matrix<double> Values, Matrix<double> Rest);

    /// <summary>
    /// The line of an average group, if groups differ with the covariance Root * Root^T in units of the variance of the
    /// noise, and what it was worked out from. The Svds are those of T * Root for each group.
    /// </summary>
    internal sealed record Fit(
        double Criterion,
        Matrix<double> Root,
        Svd<double>[] Svds,
        Qr<double> Qr,
        Vector<double> Coefficients,
        double Variance);
}
