namespace Covary.Numerics.Tests.TimeSeries;

/// <summary>
/// The model of exponential smoothing without its steps: each value is a line and a season, plus an error, plus a
/// share of every earlier error. The error h steps before counts Level + h * Rise, and Season more in the same month.
/// </summary>
/// <remarks>
/// In the weights a, b and s of the level, the trend and the season, Level is a, Rise is a * b, and Season is
/// (1 - a) * s. If the errors are normal, so are all values together, with a covariance of L * L^T for the table L of
/// these shares. So the likelihood and the errors of forecasts follow from least squares, without any filter.
/// </remarks>
internal sealed record SmoothingModel(int Period, bool HasTrend, double Level, double Rise, double Season)
{
    // the first value of each month, less the first of all, and with a trend the rise at each step
    private int Unknowns => HasTrend ? Period + 1 : Period;
    private int Weights => 1 + (HasTrend ? 1 : 0) + (Period > 1 ? 1 : 0);

    /// <summary>
    /// The misses and the forecasts of a fit give its weights away: value - miss is a line and a season, plus the
    /// weights times sums of the earlier misses. That is a regression, and Off is the largest error left in it.
    /// </summary>
    public static (SmoothingModel Model, double Off) Of(
        double[] values, double[] misses, double[] forecasts, int period, bool hasTrend)
    {
        // a forecast is a value whose miss is 0
        double[] errors = [.. misses, .. new double[forecasts.Length]];
        double[] explained = [.. values.Zip(misses, (value, miss) => value - miss), .. forecasts];

        var n = errors.Length;
        double[][] sums = [new double[n], new double[n], new double[n]];
        for (var i = 1; i < n; i++)
        {
            sums[0][i] = sums[0][i - 1] + errors[i - 1];
            if (hasTrend) sums[1][i] = sums[1][i - 1] + sums[0][i];
            if (period > 1 && i >= period) sums[2][i] = sums[2][i - period] + errors[i - period];
        }

        for (var round = 0; round < 2; round++)
            RemoveColumns(LineAndSeason(n, period, hasTrend), [.. sums, explained]);
        var weights = SolveClosest(sums, explained);
        var off = explained.Select((y, i) => Math.Abs(y - sums.Select((sum, k) => weights[k] * sum[i]).Sum())).Max();

        return (new SmoothingModel(period, hasTrend, weights[0], weights[1], weights[2]), off);
    }

    /// <summary>
    /// -2 * the log likelihood, apart from a constant. If it is restricted, it is the likelihood of what no line and
    /// season can change (REML), and otherwise that of the values.
    /// </summary>
    public double CostOf(double[] values, bool isRestricted) =>
        CostWithoutStart(WithoutLineAndSeason(values, Period, HasTrend), isRestricted);

    /// <summary>Whether there are enough values for Akaike's criterion, which divides by n - k - 1.</summary>
    public static bool HasAicc(int values, int period, bool hasTrend) => values - Fitted(period, hasTrend) - 1 > 0;

    /// <summary>Akaike's criterion for small samples, at the weights that make it lowest.</summary>
    public static double LowestAicc(double[] values, int period, bool hasTrend)
    {
        double n = values.Length, k = Fitted(period, hasTrend);

        // the price of k numbers does not depend on the weights, so the most likely ones make the whole lowest
        var cost = MostLikely(values, period, hasTrend, isRestricted: false).CostOf(values, isRestricted: false);
        return cost - n * Math.Log(n) + 2 * k * n / (n - k - 1);
    }

    /// <summary>The start, the weights, and the size of the errors.</summary>
    private static int Fitted(int period, bool hasTrend)
    {
        var model = new SmoothingModel(period, hasTrend, 0, 0, 0);
        return model.Unknowns + model.Weights + 1;
    }

    /// <summary>How closely the misses still follow a line or a season: 0 for the start that fits best.</summary>
    public double LeftIn(double[] misses) =>
        LineAndSeason(misses.Length, Period, HasTrend).Select(Errors).Max(column =>
            Math.Abs(Dot(column, misses)) / Math.Sqrt(Dot(column, column) * Dot(misses, misses)));

    /// <summary>
    /// The standard deviation of the error of a forecast for the sum of these steps, and its degrees of freedom.
    /// </summary>
    public (double Deviation, int DegreesOfFreedom) ErrorOfSum(double[] misses, int first, int last)
    {
        var n = misses.Length;
        var columns = LineAndSeason(n + last, Period, HasTrend);
        double[][] errors = [.. columns.Select(column => Errors(column[..n]))];
        int[] steps = [.. Enumerable.Range(first, last - first + 1)];

        // 1 more in an unknown adds its column to the steps ahead, and takes its errors from the misses, of which the
        // steps ahead get their shares
        double[] effects = [.. columns.Select((column, k) => steps.Sum(step =>
            column[n + step - 1] - errors[k].Select((error, i) => Share(n + step - 1 - i) * error).Sum()))];

        // the unknowns were fitted. With U for the table of their errors, that gives a variance of
        // effects^T * (U^T * U)^-1 * effects. Gram-Schmidt, with the effects as one more row, makes it a sum of squares
        var variance = 0.0;
        for (var k = 0; k < errors.Length; k++)
        {
            var size = Dot(errors[k], errors[k]);
            variance += effects[k] * effects[k] / size;
            for (var j = k + 1; j < errors.Length; j++)
                effects[j] -= Remove(errors[k], size, errors[j]) * effects[k];
        }

        // each error still to come counts in its own step, and has a share in the later ones
        for (var i = 1; i <= last; i++)
        {
            var effect = steps.Where(step => step >= i).Sum(step => Share(step - i));
            variance += effect * effect;
        }

        var degreesOfFreedom = n - Unknowns - Weights;
        return (Math.Sqrt(variance * Dot(misses, misses) / degreesOfFreedom), degreesOfFreedom);
    }

    /// <summary>The most likely weights: a grid over all, then ever smaller steps from its low points.</summary>
    public static SmoothingModel MostLikely(double[] values, int period, bool hasTrend, bool isRestricted)
    {
        var y = WithoutLineAndSeason(values, period, hasTrend); // they change only the start
        SmoothingModel Model(double[] w) => new(period, hasTrend, w[0], w[0] * w[1], (1 - w[0]) * w[2]);
        double CostAt(double[] w) => Model(w).CostWithoutStart(y, isRestricted);

        // a level that learns as slowly as a mean of all n values has a weight of about 1 / n
        double[] shares = [0, 0.06, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1];
        double[] levels = [0, 0.2 / y.Length, 1.0 / y.Length, .. shares[1..]];
        var trends = hasTrend ? shares : [0];
        var seasons = period > 1 ? shares : [0];
        var grid = new Dictionary<(int, int, int), double>();
        for (var i = 0; i < levels.Length; i++)
            for (var j = 0; j < trends.Length; j++)
                for (var k = 0; k < seasons.Length; k++) grid[(i, j, k)] = CostAt([levels[i], trends[j], seasons[k]]);

        var lowest = grid.Where(point =>
        {
            var ((i, j, k), cost) = point;
            (int, int, int)[] neighbors =
                [(i - 1, j, k), (i + 1, j, k), (i, j - 1, k), (i, j + 1, k), (i, j, k - 1), (i, j, k + 1)];
            return neighbors.All(next => cost <= grid.GetValueOrDefault(next, double.PositiveInfinity));
        }).OrderBy(point => point.Value).Take(4);

        return lowest.Select(point =>
        {
            var ((i, j, k), cost) = point;
            double[] w = [levels[i], trends[j], seasons[k]];
            double[] steps = [Math.Max(w[0] / 2, 0.1 / y.Length), hasTrend ? 0.05 : 0, period > 1 ? 0.05 : 0];
            for (var halvings = 0; halvings < 6;)
            {
                var before = cost;
                for (var side = 0; side < 6; side++)
                {
                    double[] next = [.. w];
                    next[side / 2] = Math.Clamp(w[side / 2] + (side % 2 == 0 ? 1 : -1) * steps[side / 2], 0, 1);
                    if (next[side / 2] == w[side / 2]) continue;
                    var there = CostAt(next);
                    if (there < cost) (w, cost) = (next, there);
                }

                if (before - cost > 1e-3) continue;
                steps = [.. steps.Select(step => step / 2)];
                halvings++;
            }

            return (Model: Model(w), Cost: cost);
        }).MinBy(end => end.Cost).Model;
    }

    /// <summary>The errors of the closest line and season, of a regression that learns nothing on the way.</summary>
    public static double[] WithoutLineAndSeason(double[] values, int period, bool hasTrend)
    {
        // twice, because the first time leaves a share of 1e-16 of large values
        double[] rest = [.. values];
        for (var round = 0; round < 2; round++) RemoveColumns(LineAndSeason(rest.Length, period, hasTrend), [rest]);
        return rest;
    }

    private double CostWithoutStart(double[] values, bool isRestricted)
    {
        double[][] columns = [.. LineAndSeason(values.Length, Period, HasTrend).Select(Errors)];
        var errors = Errors(values);
        var logDeterminant = RemoveColumns(columns, [errors]);

        var logSquares = Math.Log(Dot(errors, errors));

        // each value is its forecast and an error of size 1, so det(L) is 1 and the plain likelihood has no determinant
        return isRestricted ? (values.Length - Unknowns) * logSquares + logDeterminant : values.Length * logSquares;
    }

    /// <summary>What an error counts in the value this many steps later.</summary>
    private double Share(int steps) =>
        steps == 0 ? 1 : Level + steps * Rise + (steps % Period == 0 ? Season : 0);

    /// <summary>Solves L * errors = values from the top: each value minus the shares of the errors before it.</summary>
    private double[] Errors(double[] values)
    {
        // the sums of the errors, of h * the error h steps before, and of those in the same month
        var (sum, rising, months) = (0.0, 0.0, new double[Period]);
        var errors = new double[values.Length];
        for (int i = 0, month = 0; i < errors.Length; i++, month = month + 1 == Period ? 0 : month + 1)
        {
            errors[i] = values[i] - Level * sum - Rise * rising - Season * months[month];
            sum += errors[i];
            rising += sum;
            months[month] += errors[i];
        }

        return errors;
    }

    /// <summary>A column of 1, one with a 1 in each later month, and with a trend one that rises.</summary>
    private static double[][] LineAndSeason(int n, int period, bool hasTrend)
    {
        var columns = new double[hasTrend ? period + 1 : period][];
        for (var k = 0; k < columns.Length; k++) columns[k] = new double[n];
        for (var i = 0; i < n; i++)
        {
            columns[0][i] = 1;
            if (i % period > 0) columns[i % period][i] = 1;
            if (hasTrend) columns[period][i] = i + 1;
        }

        return columns;
    }

    /// <summary>
    /// Takes each column out of the later ones and out of the others (Gram-Schmidt). The squares left multiply to
    /// det(U^T * U) for the table U of the columns. Gives the log of that.
    /// </summary>
    private static double RemoveColumns(double[][] columns, double[][] others)
    {
        var logDeterminant = 0.0;
        for (var k = 0; k < columns.Length; k++)
        {
            var size = Dot(columns[k], columns[k]);
            logDeterminant += Math.Log(size);
            for (var j = k + 1; j < columns.Length; j++) Remove(columns[k], size, columns[j]);
            foreach (var other in others) Remove(columns[k], size, other);
        }

        return logDeterminant;
    }

    /// <summary>The factors that bring the sum of factor * column closest to y. One that y cannot tell is 0.</summary>
    private static double[] SolveClosest(double[][] columns, double[] y)
    {
        double[][] left = [.. columns.Select(column => column.ToArray())];
        double[] rest = [.. y];
        var upper = new double[left.Length, left.Length];
        var factors = new double[left.Length];
        for (var k = 0; k < left.Length; k++)
        {
            var size = Dot(left[k], left[k]);
            if (size <= 1e-20 * Dot(columns[k], columns[k])) continue;
            for (var j = k + 1; j < left.Length; j++) upper[k, j] = Remove(left[k], size, left[j]);
            factors[k] = Remove(left[k], size, rest);
        }

        for (var k = left.Length - 1; k >= 0; k--)
        {
            for (var j = k + 1; j < left.Length; j++) factors[k] -= upper[k, j] * factors[j];
        }

        return factors;
    }

    /// <summary>Takes out the share of a column, so that the rest is at right angles to it. Gives that share.</summary>
    private static double Remove(double[] column, double size, double[] from)
    {
        var share = Dot(column, from) / size;
        for (var i = 0; i < from.Length; i++) from[i] -= share * column[i];
        return share;
    }

    private static double Dot(double[] a, double[] b)
    {
        var sum = 0.0;
        for (var i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }
}
