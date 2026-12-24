using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>How the simplex method ended.</summary>
internal enum SimplexOutcome { Optimal, Infeasible, Unbounded, NotFound }

/// <summary>
/// The simplex method. A table writes some variables as sums of the others, which are held on a limit. Each step lets
/// one of those go until some variable meets a limit, and holds that one in its place.
/// </summary>
/// <remarks>
/// The most 3x + 5y, with x at most 4, b = 2y at most 12 and c = 3x + 2y at most 18, from x = 0 and y = 0:
/// <para>
/// 1. y gains the most for each 1, so let it go. b stops it at y = 6. Hold b, and write the rest with x and b:
/// y = b / 2, c = 3x + b, and the value is 3x + 2.5b.
/// </para>
/// <para>
/// 2. x still gains, so let it go. c stops it at x = 2. Hold c: x = (c - b) / 3, and the value is c + 1.5b.
/// </para>
/// <para>
/// 3. b and c are at their most, so nothing gains, and the value is 18 + 1.5 * 12 = 36. The 1 and the 1.5 are the
/// shadow prices. The code looks for the lowest cost, so there the costs are -3 and -5.
/// </para>
/// </remarks>
internal sealed class Simplex
{
    private readonly SimplexTable _table;
    private readonly int _n; // inputs
    private readonly int _m; // constraints
    private readonly double _rounded; // a sum rounds by about 1e-16 of the size of its terms, for each of them

    // the numbers in the table have a size near 1, so one that is smaller than 1e-10 is mostly rounding. But where
    // factors are 1e7 apart, a slope of 5e-11 is real. So from where it first looks like the end, each number is
    // compared with the size of its own terms
    private readonly double[] _tiny;
    private bool _isNearEnd;

    private double[] _slopes = [];

    public Simplex(SimplexTable table)
    {
        _table = table;
        (_n, _m) = (table.Inputs, table.Constraints);
        _rounded = 1e-16 * (_n + _m);
        _tiny = [.. Enumerable.Repeat(1e-10, _n + _m + 1)];
    }

    public Simplex(Matrix<double> rows, double[] low, double[] high)
        : this(new SimplexTable(rows, low, high, []))
    {
    }

    public Vector<double> Position => _table.Position;

    /// <summary>The variables that cannot all keep their limits, or the inputs that nothing stops.</summary>
    public IEnumerable<int> Blamed { get; private set; } = [];

    /// <summary>
    /// The cost is a sum of the held variables. So the slope of a held constraint is its shadow price, and a constraint
    /// that is not held has a price of 0.
    /// </summary>
    public double[] ShadowPrices { get; private set; } = [];

    /// <summary>Finds the lowest cost.</summary>
    public SimplexOutcome Solve()
    {
        var (isStuck, isRebuilt) = (false, false);

        // most programs need fewer than 20 steps for each input and constraint
        for (var steps = 0; steps < 100 * (_n + _m); steps++)
        {
            var cost = _table.Values[^1];
            if (Step(isStuck) is not { } outcome)
            {
                isStuck = _table.Values[^1] == cost; // often a degenerate corner, where many limits meet
                isRebuilt = false;

                // the rounding of many steps would hide which limits meet at a corner, and Bland's rule needs to know
                if ((steps + 1) % (_n + _m) == 0 && !_table.Rebuild([.. _table.Held])) return SimplexOutcome.NotFound;
                continue;
            }

            // it looks like the end, so look again without the rounding of all the steps so far
            if (isRebuilt)
                return outcome == SimplexOutcome.Optimal && !(_table.Refine() && IsLowest())
                    ? SimplexOutcome.NotFound
                    : outcome;
            if (!_table.Rebuild([.. _table.Held])) return SimplexOutcome.NotFound;
            (isRebuilt, _isNearEnd) = (true, true);
        }

        return SimplexOutcome.NotFound;
    }

    /// <summary>Lets one variable go and holds another, or says how the method ends if there is none.</summary>
    private SimplexOutcome? Step(bool isStuck)
    {
        // first bring every variable inside its limits, and only then lower the cost: phases 1 and 2 in a textbook
        int[] broken = [.. Enumerable.Range(0, _m).Where(i => _table.Outside(_table.Summed[i]) != 0)];
        var (slopes, rounding) = Slopes(broken);

        var column = ChooseToLetGo(slopes, rounding, isStuck);
        if (column < 0)
        {
            _slopes = slopes;
            ShadowPrices = _table.ShadowPrices(
                [.. slopes.Select((slope, j) => Math.Abs(slope) > rounding[j] ? slope : 0)]);
            var held = _table.Held.Where((_, j) => Math.Abs(slopes[j]) > rounding[j]);
            Blamed = [.. broken.Select(i => _table.Summed[i]), .. held];
            if (broken.Length == 0) return SimplexOutcome.Optimal;
            return IsImpossible(slopes) ? SimplexOutcome.Infeasible : SimplexOutcome.NotFound;
        }

        var released = _table.Held[column];
        var direction = -Math.Sign(slopes[column]); // downhill
        (var rates, rounding) = Rates(column);
        var (distance, row, limit) = FirstLimit(rates, rounding, column, direction, isStuck);
        if (double.IsInfinity(distance))
        {
            var moving = _table.Summed.Where((_, i) => Math.Abs(rates[i]) > rounding[i]).Append(released);
            Blamed = [.. moving.Where(v => v < _n)];
            return SimplexOutcome.Unbounded;
        }

        for (var i = 0; i <= _m; i++)
        {
            _table.Values[_table.Summed[i]] += rates[i] * direction * distance;
        }

        if (row < 0)
        {
            _table.Values[released] = limit; // it met its own other limit
            return null;
        }

        _table.Values[released] += direction * distance;
        _table.Values[_table.Summed[row]] = limit;
        _table.Swap(row, column);

        return null;
    }

    /// <summary>
    /// How much the cost changes for each 1 that a held variable goes up: its reduced cost. A slope that is at most
    /// Rounding counts as 0.
    /// </summary>
    private (double[] Slopes, double[] Rounding) Slopes(int[] broken)
    {
        var slopes = new double[_n];
        if (broken.Length == 0) _table.Factors.Row(_m).CopyTo(slopes);

        // until every limit is kept, the cost is how far the variables are outside of theirs
        foreach (var i in broken)
        {
            Entries.MultiplyAdd(_table.Factors.Row(i), _table.Outside(_table.Summed[i]), slopes, slopes);
        }

        return _isNearEnd ? Corrected(slopes, broken) : (slopes, _tiny);
    }

    /// <summary>The column of a held variable that lowers the cost if it moves off its limit, or -1.</summary>
    private int ChooseToLetGo(double[] slopes, double[] rounding, bool isStuck)
    {
        // the steepest one is usually quickest. But where many limits meet, that can go round in a circle without
        // moving. Taking the first variable that will do, here and in FirstLimit, never does. This is Bland's rule
        var best = -1;
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            var canMove = slopes[j] < -rounding[j]
                ? _table.Values[v] < _table.High[v]
                : slopes[j] > rounding[j] && _table.Values[v] > _table.Low[v];
            if (!canMove) continue;

            if (best < 0 || (isStuck ? v < _table.Held[best] : Math.Abs(slopes[j]) > Math.Abs(slopes[best]))) best = j;
        }

        return best;
    }

    /// <summary>
    /// How far a held variable can move, and the row of the variable that stops it, at which limit. Row -1 is itself.
    /// </summary>
    private (double Distance, int Row, double Limit) FirstLimit(
        double[] rates, double[] rounding, int column, int direction, bool isStuck)
    {
        // its own other limit, and then whichever comes first
        var released = _table.Held[column];
        var limit = direction > 0 ? _table.High[released] : _table.Low[released];
        var (distance, row) = (Math.Abs(limit - _table.Values[released]), -1);

        for (var i = 0; i < _m; i++)
        {
            var rate = rates[i] * direction;
            if (Math.Abs(rate) <= rounding[i]) continue;

            var v = _table.Summed[i];
            var next = NextLimit(v, isRising: rate > 0);
            var distanceToNext = Math.Max(0, (next - _table.Values[v]) / rate);

            var isFirst = distanceToNext < distance
                || isStuck && row >= 0 && distanceToNext == distance && v < _table.Summed[row]; // Bland's rule again
            if (isFirst) (distance, row, limit) = (distanceToNext, i, next);
        }

        return (distance, row, limit);
    }

    /// <summary>
    /// The limit where a moving variable stops. One that is outside of its limits may go further out, and on the way in
    /// it stops at the first limit that it reaches.
    /// </summary>
    private double NextLimit(int v, bool isRising) => (_table.Outside(v), isRising) switch
    {
        (1, true) => double.PositiveInfinity,
        (-1, false) => double.NegativeInfinity,
        (-1, true) or (0, false) => _table.Low[v],
        _ => _table.High[v]
    };

    // the rest is about rounding. Each part says what goes wrong without it

    /// <summary>
    /// Corrects the slopes with the rows of the caller, and says how large their rounding can be. Without it, a slope
    /// of 5e-11 beside a limit of 1e7 was left out, and the value was 2 where 1 is possible.
    /// </summary>
    private (double[] Slopes, double[] Rounding) Corrected(double[] slopes, int[] broken)
    {
        // the cost of each input, as in Slopes. A constraint has none of its own
        var missing = new double[_n + _m];
        var costs = missing.AsSpan(0, _n);
        if (broken.Length == 0) _table.Rows.Row(_m).CopyTo(costs);
        foreach (var v in broken.Select(i => _table.Summed[i]))
        {
            if (v < _n) costs[v] += _table.Outside(v);
            else Entries.MultiplyAdd(_table.Rows.Row(v - _n), _table.Outside(v), costs, costs);
        }

        // each slope times its held variable should add up to that, so find what is missing
        var sizes = new double[_n + _m];
        Entries.Abs(missing, sizes);
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            var row = v < _n ? [] : _table.Rows.Row(v - _n);
            if (v < _n) (missing[v], sizes[v]) = (missing[v] - slopes[j], sizes[v] + Math.Abs(slopes[j]));
            for (var k = 0; k < row.Length; k++)
            {
                missing[k] -= slopes[j] * row[k];
                sizes[k] += Math.Abs(slopes[j] * row[k]);
            }
        }

        // the inputs follow the held variables, and so does what they miss
        var rounding = new double[_n];
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            (slopes[j], rounding[j]) = (slopes[j] + missing[v], _rounded * sizes[v]);
        }

        for (var i = 0; i < _m; i++)
        {
            var v = _table.Summed[i];
            if (v >= _n) continue;

            var row = _table.Factors.Row(i);
            for (var j = 0; j < _n; j++)
            {
                slopes[j] += row[j] * missing[v];
                rounding[j] += _rounded * Math.Abs(row[j]) * sizes[v];
            }
        }

        return (slopes, rounding);
    }

    /// <summary>
    /// How fast each summed variable goes up with a held one, and how large the rounding of that can be. Near the end
    /// it is corrected as the slopes are. Without it, a limit that is met slowly was passed, and the value seemed to
    /// have no end.
    /// </summary>
    private (double[] Rates, double[] Rounding) Rates(int column)
    {
        var rates = new double[_m + 1];
        for (var i = 0; i <= _m; i++) rates[i] = _table.Factors[i, column];
        if (!_isNearEnd) return (rates, _tiny);

        // from how fast the inputs go up, add up how fast each constraint does
        var (sums, sizes) = (new double[_n + _m + 1], new double[_n + _m + 1]);
        if (_table.Held[column] < _n) sums[_table.Held[column]] = 1;
        for (var i = 0; i < _m; i++)
        {
            if (_table.Summed[i] < _n) sums[_table.Summed[i]] = rates[i];
        }

        for (var i = 0; i <= _m; i++)
        {
            var row = _table.Rows.Row(i);
            for (var k = 0; k < _n; k++)
            {
                sums[_n + i] += row[k] * sums[k];
                sizes[_n + i] += Math.Abs(row[k] * sums[k]);
            }
        }

        // the held ones should go up by 1 or stand still, and the others follow what is missing of that
        var rounding = new double[_m + 1];
        for (var i = 0; i <= _m; i++)
        {
            var row = _table.Factors.Row(i);
            (rates[i], rounding[i]) = (sums[_table.Summed[i]], _rounded * sizes[_table.Summed[i]]);
            for (var j = 0; j < _n; j++)
            {
                var v = _table.Held[j];
                rates[i] += row[j] * ((j == column ? 1 : 0) - sums[v]);
                rounding[i] += _rounded * Math.Abs(row[j]) * sizes[v];
            }
        }

        return (rates, rounding);
    }

    /// <summary>
    /// Proves from the rows of the caller that no position keeps every limit. If one did, it would be outside of them
    /// by 0. With x + y = 3, and x and y at most 1, every position is outside by at least 1. A textbook calls this
    /// Farkas' lemma. Without it, factors of 1e-6 beside 1e6 can make a program look impossible that has an answer.
    /// </summary>
    private bool IsImpossible(double[] slopes)
    {
        var (bound, size) = LowerBound(slopes, new double[_n]);

        return bound > _rounded * size;
    }

    /// <summary>
    /// Proves that no position costs less than this one, and that rounding leaves about 5 digits of its cost. Without
    /// it, two constraints that are nearly the same gave 3.106 where 3 is the most.
    /// </summary>
    private bool IsLowest()
    {
        var x = _table.Values.AsSpan(0, _n);
        var costs = _table.Rows.Row(_m);
        var (bound, size) = LowerBound(_slopes, costs);

        // a held input is exact, but a summed one that should be 0 is only known to 1e-16 of the largest. So count each
        // of those as 1e-4 of the largest too
        var least = 1e-4 * Math.Abs(TensorPrimitives.MaxMagnitude(x));
        var terms = 0.0;
        for (var j = 0; j < _n; j++) terms += Math.Abs(costs[j] * x[j]);
        foreach (var v in _table.Summed.Where(v => v < _n)) terms += Math.Abs(costs[v]) * least;

        return Math.Abs(TensorPrimitives.Dot(costs, x) - bound) + 1e-16 * size <= 1e-5 * terms;
    }

    /// <summary>
    /// What every position costs at least, and the size of the terms in that. With x + y at least 3 and y at least 0,
    /// a cost of 2x + 5y is 2 * (x + y) + 3y, so at least 6. The 2 is the price of the constraint, and any prices give
    /// such a bound. This is weak duality.
    /// </summary>
    private (double Bound, double Size) LowerBound(double[] slopes, ReadOnlySpan<double> costs)
    {
        // a broken constraint counts too, with how far it is outside as its price
        var prices = new double[_m];
        for (var i = 0; i < _m; i++) prices[i] = -_table.Outside(_n + i);
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            var limit = (slopes[j] > 0 ? _table.Low : _table.High)[v];

            // beside a missing limit a slope is 0 apart from rounding, but 1e-17 times infinity would still be infinite
            if (v < _n || double.IsInfinity(limit)) continue;
            prices[v - _n] = slopes[j];
        }

        // each constraint costs at least its price times its limit, and rest is what that leaves of each input
        var (bound, size) = (0.0, 0.0);
        var (rest, totals) = (costs.ToArray(), new double[_n]);
        Entries.Abs(costs, totals);
        for (var i = 0; i < _m; i++)
        {
            if (prices[i] == 0) continue;
            var least = prices[i] * (prices[i] > 0 ? _table.Low : _table.High)[_n + i];
            (bound, size) = (bound + least, size + Math.Abs(least));

            var row = _table.Rows.Row(i);
            for (var j = 0; j < _n; j++)
            {
                rest[j] -= prices[i] * row[j];
                totals[j] += Math.Abs(prices[i] * row[j]);
            }
        }

        // where every plan costs the same, a rest that should be 0 can be -1e-16, from the rounding of the prices, and
        // times a missing limit that is infinite. The slopes have shown that no input should move, so count such an
        // input where it is
        var priceRounding = 1e-12 * Math.Abs(TensorPrimitives.MaxMagnitude(costs));
        for (var j = 0; j < _n; j++)
        {
            // where terms of 7000 add up to -4, their rounding can look like a conflict
            size += totals[j] * Math.Abs(_table.Values[j]);
            var isRounding = Math.Abs(rest[j]) <= _rounded * totals[j] + priceRounding;
            var least = rest[j] * (isRounding ? _table.Values : rest[j] > 0 ? _table.Low : _table.High)[j];
            (bound, size) = (bound + least, size + Math.Abs(least));
        }

        return (bound, size);
    }
}
