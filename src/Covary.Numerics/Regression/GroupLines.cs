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
    public Fit MostLikely()
    {
        var size = Lines[0].Columns.Columns;
        var identity = Matrix<double>.Identity(size);

        // start as if heights and slopes varied alike, by one ratio of the variance between groups to that of the noise
        // a search only goes downhill, and there can be several lowest points, so look at the powers of 2 from 1e-6 to
        // 1e30 first. Noise below 1e-15 of y is only rounding, so no ratio is larger than that
        double AtPower(double k) => CriterionAt(Math.Pow(2, k) * identity);
        var trials = Enumerable.Range(-20, 121).Select(k => (Power: k, Criterion: AtPower(k))).ToArray();
        var ratios = trials
            .Where((trial, i) => (i == 0 || trial.Criterion < trials[i - 1].Criterion)
                && (i == trials.Length - 1 || trial.Criterion <= trials[i + 1].Criterion))
            .Select(low => Math.Pow(2, Minimum.Between(AtPower, low.Power - 1, low.Power + 1).Position))
            .Prepend(0)
            .ToArray();

        // with one height each, that ratio is all there is to find
        var best = Best(ratios.Select(ratio => TryFit(ratio * identity)));
        if (size == 1) return best;

        // from 0 every direction looks the same, so start a little above it
        var deviations = ratios.Select(ratio => Math.Sqrt(Math.Max(ratio, 0.01))).ToArray();
        var deviation = Math.Sqrt(Math.Max(best.Spread[0, 0], 0.01));

        // a rough search shows which lowest point is the best, and only that one needs all its digits
        var rough = deviations.Select(d => d * identity)
            .Concat(LinesThroughOnePoint(size, deviation))
            .Select(start => Improve(start, tolerance: 1e-3).Lower)
            .MinBy(lower => CriterionAt(Square(lower)))!;

        var (found, hasEnded) = Improve(rough, tolerance: 1e-6);
        if (!hasEnded)
            throw new CalculationException(
                "The search for how the groups differ did not end. Let fewer slopes vary, or leave out an input " +
                "that is nearly the same as another");

        return Best([TryFit(Square(found))]);

        static Fit Best(IEnumerable<Fit?> fits) =>
            fits.OfType<Fit>().MinBy(fit => fit.Criterion) ?? throw new CalculationException(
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
                Matrix<double> LowerAt(int angle, int power) => new(size, size)
                {
                    [first, first] = deviation * Math.Pow(2, power - 2) * Math.Cos(angle * Math.PI / angles),
                    [second, first] = deviation * Math.Pow(2, power - 2) * Math.Sin(angle * Math.PI / angles)
                };

                var map = Matrix<double>.Create(angles, sizes, (angle, power) =>
                    CriterionAt(Square(LowerAt(angle, power))));

                for (var angle = 0; angle < angles; angle++)
                {
                    for (var power = 0; power < sizes; power++)
                    {
                        var here = map[angle, power];
                        if (here <= map[(angle + 1) % angles, power]
                            && here <= map[(angle + angles - 1) % angles, power]
                            && (power == 0 || here <= map[angle, power - 1])
                            && (power == sizes - 1 || here <= map[angle, power + 1]))
                            yield return LowerAt(angle, power);
                    }
                }
            }
        }
    }

    /// <summary>Goes downhill from lower * lower^T to a more likely covariance of the heights and slopes.</summary>
    private (Matrix<double> Lower, bool HasEnded) Improve(Matrix<double> lower, double tolerance)
    {
        // L * L^T is a covariance for any lower triangular L, so search for the entries of L, row by row
        // short first steps, because a valley can be narrow
        var size = lower.Rows;
        var scale = lower.FrobeniusNorm;
        Matrix<double> LowerFrom(Vector<double> entries) => Matrix<double>.Create(
            size, size, (i, j) => j <= i ? scale * entries[i * (i + 1) / 2 + j] : 0);

        var start = Enumerable.Range(0, size).SelectMany(i => lower.Row(i)[..(i + 1)].ToArray());
        var found = new NelderMead<double>(initialStep: 0.1, tolerance, maxIterations: 500 * size * size)
            .Minimize(entries => CriterionAt(Square(LowerFrom(entries))), [.. start.Select(entry => entry / scale)]);

        return (LowerFrom(found.Position), found.Reason == TerminationReason.Converged);
    }

    private static Matrix<double> Square(Matrix<double> lower) => lower * lower.Transpose();

    /// <summary>Lower is more likely.</summary>
    private double CriterionAt(Matrix<double> spread) => TryFit(spread)?.Criterion ?? double.MaxValue;

    /// <summary>
    /// The line of an average group, if the lines of the groups differ with this covariance. Null if rounding makes it
    /// unusable.
    /// </summary>
    private Fit? TryFit(Matrix<double> spread)
    {
        // a line from many readings is more certain than one from few, but not more than groups differ
        // for one height each, a group of n is one row: its mean, times root(n / (1 + n * ratio))
        // with a ratio of 0.75, a group of 4 has the weight of 1 reading, one of 400 that of 1.33, and none has more
        //
        // in general the place of a line, T * (height, slopes), varies by S = I + T * spread * T^T, noise included
        // with S = C * C^T, multiplying by C^-1 makes the rows independent, with the variance of the noise again
        var sums = new List<Cholesky<double>>();
        foreach (var line in Lines)
        {
            var t = line.Columns;
            var varied = t * spread * t.Transpose();
            var withNoise = Matrix<double>.CreateSymmetric(t.Rows, (i, j) => varied[i, j] + (i == j ? 1 : 0));
            if (!Cholesky<double>.TryFactorize(withNoise, out var sum)) return null;
            sums.Add(sum);
        }

        // now it is plain least squares
        var rows = Stack([_rest, .. sums.Zip(Lines, (sum, line) => sum.SolveLower(line.Values))]);
        var x = Columns(rows, [.. Enumerable.Range(0, rows.Columns - 1)]);
        var y = rows.Column(rows.Columns - 1);
        if (Qr<double>.TryFactorize(x, out _) is not { } qr) return null;

        var coefficients = qr.SolveOnce(y);
        var squaredMisses = (y - x * coefficients).SquaredNorm;
        var degreesOfFreedom = _readings - x.Columns;

        // -2 * log likelihood, without its constants. This is REML: the determinant of X^T * X and N - p count what
        // the line has used up, as n - 1 does in the sample variance. Without them the spread comes out too small
        var criterion = sums.Sum(sum => sum.LogDeterminant)
            + qr.LogDeterminantOfSquare()
            + degreesOfFreedom * Math.Log(squaredMisses);

        return new Fit(criterion, spread, [.. sums], qr, coefficients, squaredMisses / degreesOfFreedom);
    }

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

    /// <summary>The line of an average group, and what it was worked out from.</summary>
    internal sealed record Fit(
        double Criterion,
        Matrix<double> Spread,
        Cholesky<double>[] Sums,
        Qr<double> Qr,
        Vector<double> Coefficients,
        double Variance);
}
