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
    // the numbers in the table have a size near 1, so this is far above rounding and far below what matters
    private const double Tiny = 1e-10;

    private readonly SimplexTable _table;
    private readonly int _n; // inputs
    private readonly int _m; // constraints

    public Simplex(SimplexTable table)
    {
        _table = table;
        (_n, _m) = (table.Inputs, table.Constraints);
    }

    public Simplex(Matrix<double> rows, double[] low, double[] high)
        : this(new SimplexTable(rows, low, high, []))
    {
    }

    public Vector<double> Position => _table.Position;

    /// <summary>The variables that cannot all keep their limits, or the inputs that nothing stops.</summary>
    public IEnumerable<int> Blamed { get; private set; } = [];

    /// <summary>
    /// The last row of the table writes the cost as a sum of the held variables. So the factor of a held constraint
    /// there is its shadow price, and a constraint that is not held has a price of 0.
    /// </summary>
    public double[] ShadowPrices => _table.ShadowPrices(_table.Factors.Row(_m));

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
                return outcome == SimplexOutcome.Optimal && !_table.Refine() ? SimplexOutcome.NotFound : outcome;
            if (!_table.Rebuild([.. _table.Held])) return SimplexOutcome.NotFound;
            isRebuilt = true;
        }

        return SimplexOutcome.NotFound;
    }

    /// <summary>Lets one variable go and holds another, or says how the method ends if there is none.</summary>
    private SimplexOutcome? Step(bool isStuck)
    {
        // first bring every variable inside its limits, and only then lower the cost: phases 1 and 2 in a textbook
        int[] broken = [.. Enumerable.Range(0, _m).Where(i => _table.Outside(_table.Summed[i]) != 0)];
        var slopes = Slopes(broken);

        var column = ChooseToLetGo(slopes, isStuck);
        if (column < 0)
        {
            var held = _table.Held.Where((_, j) => Math.Abs(slopes[j]) > Tiny);
            Blamed = [.. broken.Select(i => _table.Summed[i]), .. held];
            if (broken.Length == 0) return SimplexOutcome.Optimal;
            return IsImpossible(slopes) ? SimplexOutcome.Infeasible : SimplexOutcome.NotFound;
        }

        var released = _table.Held[column];
        var direction = -Math.Sign(slopes[column]); // downhill
        var (distance, row, limit) = FirstLimit(column, direction, isStuck);
        if (double.IsInfinity(distance))
        {
            var moving = _table.Summed.Where((_, i) => Math.Abs(_table.Factors[i, column]) > Tiny).Append(released);
            Blamed = [.. moving.Where(v => v < _n)];
            return SimplexOutcome.Unbounded;
        }

        for (var i = 0; i <= _m; i++)
        {
            _table.Values[_table.Summed[i]] += _table.Factors[i, column] * direction * distance;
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

    /// <summary>How much the cost changes for each 1 that a held variable goes up: its reduced cost.</summary>
    private double[] Slopes(int[] broken)
    {
        if (broken.Length == 0) return _table.Factors.Row(_m).ToArray();

        // until every limit is kept, the cost is how far the variables are outside of theirs
        var slopes = new double[_n];
        foreach (var i in broken)
        {
            Entries.MultiplyAdd(_table.Factors.Row(i), _table.Outside(_table.Summed[i]), slopes, slopes);
        }

        return slopes;
    }

    /// <summary>The column of a held variable that lowers the cost if it moves off its limit, or -1.</summary>
    private int ChooseToLetGo(double[] slopes, bool isStuck)
    {
        // the steepest one is usually quickest. But where many limits meet, that can go round in a circle without
        // moving. Taking the first variable that will do, here and in FirstLimit, never does. This is Bland's rule
        var best = -1;
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            var canMove = slopes[j] < -Tiny
                ? _table.Values[v] < _table.High[v]
                : slopes[j] > Tiny && _table.Values[v] > _table.Low[v];
            if (!canMove) continue;

            if (best < 0 || (isStuck ? v < _table.Held[best] : Math.Abs(slopes[j]) > Math.Abs(slopes[best]))) best = j;
        }

        return best;
    }

    /// <summary>
    /// How far a held variable can move, and the row of the variable that stops it, at which limit. Row -1 is itself.
    /// </summary>
    private (double Distance, int Row, double Limit) FirstLimit(int column, int direction, bool isStuck)
    {
        // its own other limit, and then whichever comes first
        var released = _table.Held[column];
        var limit = direction > 0 ? _table.High[released] : _table.Low[released];
        var (distance, row) = (Math.Abs(limit - _table.Values[released]), -1);

        for (var i = 0; i < _m; i++)
        {
            var rate = _table.Factors[i, column] * direction;
            if (Math.Abs(rate) <= Tiny) continue;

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
    /// Proves from the rows of the caller that no position keeps every limit. With x + y = 3, and x and y at most 1,
    /// the sum has to be 3, but the inputs give at most 2. A textbook calls this Farkas' lemma. Without it, factors of
    /// 1e-6 beside 1e6 can make a program look impossible that has an answer.
    /// </summary>
    private bool IsImpossible(double[] slopes)
    {
        // add up the constraints that are in conflict: each broken one, and each held one times its slope
        var weights = new double[_m];
        for (var i = 0; i < _m; i++) weights[i] = -_table.Outside(_n + i);
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            var limit = (slopes[j] > 0 ? _table.Low : _table.High)[v];

            // beside a missing limit a slope is 0 apart from rounding, but 1e-17 times infinity would still be infinite
            if (v < _n || double.IsInfinity(limit)) continue;
            weights[v - _n] = slopes[j];
        }

        // their limits say how much that has to be at least
        var (least, most, size) = (0.0, 0.0, 0.0);
        for (var i = 0; i < _m; i++)
        {
            if (weights[i] == 0) continue;
            var limit = weights[i] * (weights[i] > 0 ? _table.Low : _table.High)[_n + i];
            (least, size) = (least + limit, size + Math.Abs(limit));
        }

        // it is also a sum of the inputs, and their limits say how much it can be at most
        for (var j = 0; j < _n; j++)
        {
            var (factor, total) = (0.0, 0.0);
            for (var i = 0; i < _m; i++)
            {
                factor += weights[i] * _table.Rows[i, j];
                total += Math.Abs(weights[i] * _table.Rows[i, j]);
            }

            // where terms of 7000 add up to -4, their rounding can look like a conflict
            size += total * Math.Abs(_table.Values[j]);
            if (Math.Abs(factor) <= SimplexTable.RoundedZero * total) continue;
            var limit = factor * (factor > 0 ? _table.High : _table.Low)[j];
            (most, size) = (most + limit, size + Math.Abs(limit));
        }

        return least > most + SimplexTable.RoundedLimit * size;
    }
}
