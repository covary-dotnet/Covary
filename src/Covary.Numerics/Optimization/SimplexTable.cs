using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

/// <summary>
/// Writes some variables of a program as sums of the others. The simplex method and a quadratic program both work by
/// swapping one of each.
/// </summary>
/// <remarks>
/// For a = x and c = 3x + 2y, the inputs x and y come first, and a and c are sums of them. Hold c at 18 in place of y,
/// and the table has y = (c - 3x) / 2 in its row: the numbers are the same, but now c stays at 18 when x moves.
/// </remarks>
internal sealed class SimplexTable
{
    // the terms of a sum can have any size, so the next two are relative to it
    // a factor this small is what rounding left of a 0. Kept, it makes 0 = 1e-17, which breaks a limit of 0
    public const double RoundedZero = 1e-13;

    // a sum this far outside of its limit is still on it, and only rounded
    public const double RoundedLimit = 1e-12;

    private readonly int _n; // inputs
    private readonly int _m; // constraints

    private readonly double[] _sizes; // for each sum, the total of its terms without their signs

    /// <param name="rows">The factors of each constraint, and the costs in the last row.</param>
    /// <param name="low">The lower limits of the inputs, and then of the constraints.</param>
    /// <param name="high">The upper limits, in the same order.</param>
    /// <param name="bends">How much each input bends the value, or [] if none does.</param>
    public SimplexTable(Matrix<double> rows, double[] low, double[] high, ReadOnlySpan<double> bends)
    {
        (_m, _n) = (rows.Rows - 1, rows.Columns);
        Scales = FindScales(rows, bends);
        Rows = Matrix<double>.Create(_m + 1, _n, (i, j) => rows[i, j] * Scales[j] / Scales[_n + i]);
        Factors = Rows.Copy();
        Low = [.. low.Zip(Scales, (limit, scale) => limit / scale)];
        High = [.. high.Zip(Scales, (limit, scale) => limit / scale)];
        Values = new double[_n + _m + 1];
        _sizes = new double[_n + _m + 1];

        // begin with every input held at 0, or on its limit nearest to 0. Beside a limit of -1e15, which only means
        // that there is none, the other numbers would lose their digits
        Held = [.. Enumerable.Range(0, _n)];
        Summed = [.. Enumerable.Range(_n, _m + 1)];
        for (var j = 0; j < _n; j++) Values[j] = Math.Clamp(0, Low[j], High[j]);

        AddUp();
    }

    public int Inputs => _n;

    public int Constraints => _m;

    /// <summary>
    /// The variables are the inputs, 0 to n - 1, then the sum of each constraint, and last the cost, which has no
    /// limits.
    /// </summary>
    public double[] Values { get; }

    public double[] Low { get; }

    public double[] High { get; }

    /// <summary>The variable Summed[i] is the sum of Factors[i, j] times the variable Held[j].</summary>
    /// <remarks>Textbooks call the summed variables basic, and the held ones nonbasic.</remarks>
    public Matrix<double> Factors { get; private set; }

    public int[] Summed { get; }

    public int[] Held { get; }

    /// <summary>What each variable was divided by. The values, limits and factors here are in those units.</summary>
    public double[] Scales { get; }

    /// <summary>The factors before the first swap, for looking again without the rounding of the swaps.</summary>
    public Matrix<double> Rows { get; }

    /// <summary>The inputs in the units of the caller, and within their limits exactly.</summary>
    public Vector<double> Position =>
        Vector<double>.Create(_n, j => Math.Clamp(Values[j], Low[j], High[j]) * Scales[j]);

    /// <summary>Checks the constraints and the limits, and begins with every input held.</summary>
    public static SimplexTable Create(
        Vector<double> costs,
        ReadOnlySpan<LinearConstraint> constraints,
        ReadOnlySpan<double> lower,
        ReadOnlySpan<double> upper,
        ReadOnlySpan<double> bends = default)
    {
        var (inputs, count) = (costs.Length, constraints.Length);
        CheckConstraints(constraints, inputs);
        var lowest = LimitsOr(double.NegativeInfinity, lower, inputs, nameof(lower));
        var highest = LimitsOr(double.PositiveInfinity, upper, inputs, nameof(upper));
        for (var i = 0; i < inputs; i++)
        {
            if (!LinearConstraint.IsRange(lowest[i], highest[i]))
                throw new ArgumentException(
                    $"lower[{i}] is {lowest[i]}, but upper[{i}] is {highest[i]}", nameof(lower));
        }

        // a row for each constraint, and the one to minimise last
        var rows = new Matrix<double>(count + 1, inputs);
        for (var i = 0; i < count; i++)
        {
            constraints[i].Factors.CopyTo(rows.WritableRow(i));
            lowest.Add(constraints[i].Lower);
            highest.Add(constraints[i].Upper);
        }

        costs.AsSpan().CopyTo(rows.WritableRow(count));

        return new SimplexTable(rows, [.. lowest], [.. highest], bends);
    }

    /// <summary>
    /// The shadow price of each constraint, from how much the cost changes for each 1 of each held variable. For a
    /// constraint that is not held it is 0.
    /// </summary>
    public double[] ShadowPrices(ReadOnlySpan<double> slopes)
    {
        var prices = new double[_m];
        for (var j = 0; j < _n; j++)
        {
            if (Held[j] >= _n) prices[Held[j] - _n] = slopes[j] * Scales[^1] / Scales[Held[j]];
        }

        return prices;
    }

    /// <summary>Holds the variable of a row, and makes the variable of a column a sum instead: a pivot.</summary>
    public void Swap(int row, int column)
    {
        // y = p * x + rest gives x = y / p - rest / p, and that goes into every other row in place of x
        var pivot = Factors[row, column];
        var solved = Factors.Row(row).ToArray();
        Entries.Divide(solved, -pivot, solved);
        solved[column] = 1 / pivot;

        for (var i = 0; i <= _m; i++)
        {
            var factor = Factors[i, column];
            if (i == row || factor == 0) continue;

            var other = Factors.WritableRow(i);
            other[column] = 0;
            Entries.MultiplyAdd(solved, factor, other, other);
        }

        solved.CopyTo(Factors.WritableRow(row));
        (Summed[row], Held[column]) = (Held[column], Summed[row]);
    }

    private static void CheckConstraints(ReadOnlySpan<LinearConstraint> constraints, int inputs)
    {
        for (var i = 0; i < constraints.Length; i++)
        {
            if (constraints[i] is null) throw new ArgumentException($"constraints[{i}] is null", nameof(constraints));
            if (constraints[i].Factors.Length != inputs)
                throw new ArgumentException(
                    $"constraints[{i}] has {constraints[i].Factors.Length} factors, but there are {inputs} inputs",
                    nameof(constraints));
        }
    }

    /// <summary>The limit of each input, or none for each if the caller gave no limits.</summary>
    public static List<double> LimitsOr(double none, ReadOnlySpan<double> limits, int inputs, string name)
    {
        if (IsLeftOut(limits)) return [.. Enumerable.Repeat(none, inputs)];
        if (limits.Length != inputs)
            throw new ArgumentException($"Expected {inputs} limits, but got {limits.Length}", name);

        return [.. limits];
    }

    // the rest is about rounding. Each part says what goes wrong without it

    /// <summary>
    /// Writes the table again from the rows of the caller, with only the swaps that the end needs. Without it, the
    /// rounding of many steps broke a limit, or called a program impossible that has an answer. Returns false if the
    /// held variables do not decide the others.
    /// </summary>
    public bool Rebuild(HashSet<int> toHold)
    {
        Factors = Rows.Copy();
        for (var j = 0; j < _n; j++) Held[j] = j;
        for (var i = 0; i <= _m; i++) Summed[i] = _n + i;

        // each constraint to hold takes the place of an input. The largest factor first loses the fewest digits
        int[] rows = [.. Enumerable.Range(0, _m).Where(i => toHold.Contains(_n + i))];
        foreach (var _ in rows)
        {
            var (best, row, column) = (0.0, -1, -1);
            foreach (var i in rows)
            {
                if (Summed[i] < _n) continue;
                for (var j = 0; j < _n; j++)
                {
                    if (toHold.Contains(Held[j]) || Math.Abs(Factors[i, j]) <= best) continue;
                    (best, row, column) = (Math.Abs(Factors[i, j]), i, j);
                }
            }

            if (row < 0) return false;
            Swap(row, column);
        }

        AddUp();
        return true;
    }

    /// <summary>Works out every sum from the held values.</summary>
    private void AddUp()
    {
        for (var i = 0; i <= _m; i++)
        {
            var row = Factors.WritableRow(i);
            var v = Summed[i];
            (Values[v], _sizes[v]) = (0, 0);

            var rounding = RoundedZero * Math.Abs(TensorPrimitives.MaxMagnitude(row));
            for (var j = 0; j < _n; j++)
            {
                if (Math.Abs(row[j]) <= rounding) row[j] = 0;
                var term = row[j] * Values[Held[j]];
                Values[v] += term;
                _sizes[v] += Math.Abs(term);
            }
        }

        foreach (var v in Summed) PutOnLimit(v);
    }

    /// <summary>
    /// Puts a sum that is on a limit apart from rounding exactly on it. Where many limits meet, 1e-17 beside one would
    /// decide which comes first, and the steps can then go round in a circle.
    /// </summary>
    private void PutOnLimit(int v)
    {
        if (v == _n + _m) return; // the cost has no limits

        // 240x - 280y is 0 at (28, 24), and as a sum of other constraints its terms are small. But the inputs are
        // rounded too, and here its terms are 6720
        var size = _sizes[v];
        if (v >= _n)
        {
            var terms = 0.0;
            for (var j = 0; j < _n; j++) terms += Math.Abs(Rows[v - _n, j] * Values[j]);
            size = Math.Max(size, terms);
        }

        // less room than RoundedLimit, because more would hide the difference between two constraints that are nearly
        // the same
        var rounding = 1e-14 * size;
        if (Math.Abs(Values[v] - Low[v]) <= rounding) Values[v] = Low[v];
        else if (Math.Abs(Values[v] - High[v]) <= rounding) Values[v] = High[v];
    }

    /// <summary>
    /// Corrects the inputs once more with the rows of the caller. Without it, a constraint of 50 was broken by 2e-6
    /// where two rows are nearly the same. Returns false if a limit is still broken.
    /// </summary>
    public bool Refine()
    {
        // the table says how the inputs follow the held constraints, so pass on what each of those still misses
        var inputs = Values.AsSpan(0, _n);
        var missing = new double[_n];
        for (var j = 0; j < _n; j++)
        {
            var v = Held[j];
            if (v >= _n) missing[j] = Values[v] - TensorPrimitives.Dot(Rows.Row(v - _n), inputs);
        }

        for (var i = 0; i < _m; i++)
        {
            var v = Summed[i];
            if (v >= _n) continue;

            // rounding can leave 1e-17 below 0, and the root of that is NaN
            var refined = Values[v] + TensorPrimitives.Dot(Factors.Row(i), missing);
            Values[v] = Math.Clamp(refined, Low[v], High[v]);
        }

        // where an input should be 0 it is often 1e-16, so count each as at least a millionth of the largest
        var least = 1e-6 * Math.Abs(TensorPrimitives.MaxMagnitude(inputs));
        for (var i = 0; i < _m; i++)
        {
            var (sum, size) = (0.0, 0.0);
            for (var j = 0; j < _n; j++)
            {
                sum += Rows[i, j] * inputs[j];
                size += Math.Abs(Rows[i, j]) * Math.Max(Math.Abs(inputs[j]), least);
            }

            if (Math.Max(Low[_n + i] - sum, sum - High[_n + i]) > 1e-9 * size) return false;
        }

        return true;
    }

    /// <summary>-1 if a value is below its limits by more than rounding, 1 if above, and otherwise 0.</summary>
    public int Outside(int v)
    {
        var (below, above) = (Low[v] - Values[v], Values[v] - High[v]);
        if (below > RoundedLimit * Math.Max(_sizes[v], Math.Abs(Low[v]))) return -1;
        return above > RoundedLimit * Math.Max(_sizes[v], Math.Abs(High[v])) ? 1 : 0;
    }

    /// <summary>
    /// Scales for the variables that bring the sizes in the table near to 1. Without them, a factor in tonnes is so
    /// much smaller than one in grams that it counts as 0. They are powers of 2, which round nothing.
    /// </summary>
    /// <remarks>
    /// An input that bends the value by h has a unit of its own, 1 / sqrt(h), where it bends the value by 1. By the
    /// factors alone, z in 30000y + 5e-9z would look as large as y.
    /// <para>
    /// But the variance of a deposit may be 1e-34, and in x + y + z, with z in a unit of 1e17, x and y would count as
    /// rounding. So a root of h is taken as at least 1e-8 of the largest one, both in the units that the factors give.
    /// </para>
    /// </remarks>
    private static double[] FindScales(Matrix<double> table, ReadOnlySpan<double> bends)
    {
        var units = new double[table.Columns];
        var scales = Balance(table, units);
        if (bends.IsEmpty) return scales;

        // a bend below 0 is refused later
        double[] roots = [.. bends.ToArray().Select((bend, j) => Math.Sqrt(Math.Max(0, bend)) * scales[j])];
        var least = 1e-8 * roots.Max();
        for (var j = 0; j < units.Length; j++)
        {
            if (roots[j] > 0) units[j] = Math.Pow(2, Math.Round(Math.Log2(scales[j] / Math.Max(roots[j], least))));
        }

        return Balance(table, units);
    }

    /// <summary>Scales for the columns, and then the rows. A unit that is not 0 is the scale of its column.</summary>
    private static double[] Balance(Matrix<double> table, double[] units)
    {
        double[] rows = [.. Enumerable.Repeat(1.0, table.Rows)];
        double[] columns = [.. units.Select(unit => unit > 0 ? unit : 1)];

        // the scales of the columns change what the rows need. After 4 rounds, units of 1e-100 are near 1 too
        for (var round = 0; round < 4; round++)
        {
            rows = [.. rows.Select((_, i) => MiddleSize(columns.Select((scale, j) => table[i, j] * scale)))];
            columns = [.. units.Select((unit, j) => unit > 0
                ? unit
                : 1 / MiddleSize(rows.Select((scale, i) => table[i, j] / scale)))];
        }

        return [.. columns, .. rows];
    }

    /// <summary>A power of 2 halfway between the smallest and the largest size that is not 0.</summary>
    private static double MiddleSize(IEnumerable<double> values)
    {
        double[] powers = [.. values.Where(value => value != 0).Select(value => Math.Log2(Math.Abs(value)))];

        return powers.Length == 0 ? 1 : Math.Pow(2, Math.Round((powers.Min() + powers.Max()) / 2));
    }
}
