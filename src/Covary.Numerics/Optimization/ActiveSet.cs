using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.LinearAlgebra.MatrixOperations;

namespace Covary.Numerics.Optimization;

/// <summary>
/// Goes on from a corner of the simplex method to the lowest x . H . x / 2 + c . x. That is often between the corners,
/// so a held variable that is let go may stop before it meets a limit. It is then free.
/// </summary>
/// <remarks>
/// The least x^2 + y^2 - 2x - 5y, with s = x + y at most 2, from x = 0 and y = 0. The slopes are 2x - 2 and 2y - 5:
/// <para>
/// 1. y has the steepest slope, -5, so let it go. The slope would be 0 at y = 2.5, but s stops it at 2. Hold s, and
/// write y = s - x.
/// </para>
/// <para>
/// 2. For each 1 that x goes up, y now goes down, so its slope is (2x - 2) - (2y - 5) = 4x - 1. That is -1 at x = 0, so
/// let x go. It is 0 at x = 1/4 and y = 7/4, and no limit comes before that. So x is free.
/// </para>
/// <para>
/// 3. The slope of s is that of y, 2 * 7/4 - 5 = -1.5. Only more of s would lower the value, and it is at its most, so
/// this is the end. The -1.5 is its shadow price.
/// </para>
/// </remarks>
internal sealed class ActiveSet
{
    // a slope or a curvature is a sum of terms of any size, so each is compared with the total size of its own terms
    // less than this is rounding of the terms
    private const double Rounded = 1e-13;

    // this small a slope is taken for 0. The free variables are not quite at theirs, which adds to the rounding
    private const double Flat = 1e-11;

    private readonly SimplexTable _table;
    private readonly int _n; // inputs
    private readonly int _m; // constraints
    private readonly Matrix<double> _hessian;
    private readonly Matrix<double> _hessianSizes; // without the signs
    private readonly Vector<double> _costs;

    // for each variable. The others in _table.Held are on a limit, as in the simplex method
    private readonly bool[] _isFree;

    private double[] _slopes = [];
    private bool _isStuck;

    // since the last real step: what was let go, and which of those a limit stopped again
    private readonly HashSet<int> _letGo = [];
    private readonly HashSet<int> _cameBack = [];

    public ActiveSet(SimplexTable table, Matrix<double> hessian, Vector<double> costs)
    {
        _table = table;
        (_n, _m) = (table.Inputs, table.Constraints);
        _hessian = Matrix<double>.CreateSymmetric(_n, (i, j) => hessian[i, j] * table.Scales[i] * table.Scales[j]);
        _hessianSizes = Matrix<double>.CreateSymmetric(_n, (i, j) => Math.Abs(_hessian[i, j]));
        _costs = Vector<double>.Create(_n, i => costs[i] * table.Scales[i]);
        _isFree = new bool[_n + _m + 1];
    }

    /// <summary>The inputs that nothing stops.</summary>
    public IEnumerable<int> Blamed { get; private set; } = [];

    public double[] ShadowPrices => _table.ShadowPrices(_slopes);

    public SimplexOutcome Solve()
    {
        var isRebuilt = false;
        for (var steps = 0; steps < 100 * (_n + _m); steps++)
        {
            if (Step() is not { } outcome)
            {
                isRebuilt = false;
                continue;
            }

            // as in the simplex method, look again without the rounding of all the steps so far
            if (!isRebuilt)
            {
                if (!Rebuild()) return SimplexOutcome.NotFound;
                isRebuilt = true;
                continue;
            }

            // that can show that an input is beyond its limit, and then this is not the end
            if (IsInside()) return outcome == SimplexOutcome.Optimal && !IsLowest() ? SimplexOutcome.NotFound : outcome;
            if (!GoBackInside()) return SimplexOutcome.NotFound;
        }

        return SimplexOutcome.NotFound;
    }

    /// <summary>Lets one held variable go, or says how the method ends if there is none.</summary>
    private SimplexOutcome? Step()
    {
        // for each free variable, how much the inputs change if it goes up by 1, and what that does to their slopes
        int[] free = [.. Enumerable.Range(0, _n).Where(j => _isFree[_table.Held[j]])];
        var moves = Moves(free);
        var bends = (_hessian * moves).Transpose();
        var curvature = Symmetric(bends * moves);
        if (!Cholesky<double>.TryFactorize(curvature, out var cholesky)) return SimplexOutcome.NotFound;

        // bring the free ones to where their slopes are 0, if a limit stopped them on the way, or rounding is left
        var (slopes, sizes) = Slopes();
        if (free.Any(j => Math.Abs(slopes[j]) > 1e-15 * sizes[j]))
        {
            var correction = cholesky.Solve(Vector<double>.Create(free.Length, k => -slopes[free[k]]));
            if (Follow(Path(free, correction), 1).IsStopped) return null;
            (slopes, sizes) = Slopes();
        }

        var best = ChooseToLetGo(slopes, sizes, PathOf);
        if (best < 0)
        {
            // rounding of a price of 0 can have the wrong sign, as if a limit on the other side held the answer back
            _slopes = [.. slopes.Select((slope, j) =>
                _table.Values[_table.Held[j]] == (slope > 0 ? _table.Low : _table.High)[_table.Held[j]] ? slope : 0)];
            return SimplexOutcome.Optimal;
        }

        var path = PathOf(best);

        // rounding makes 1e-17 of a 0, and along a flat path of any length that would meet a limit far away. So leave
        // out an amount that alone would bend the value by almost nothing, beside the others
        double[] parts = [.. free.Select((j, k) => Math.Sqrt(curvature[k, k]) * Math.Abs(path[j]))];
        var largest = parts.Append(Math.Sqrt(Curvature(Path([best], [1])).Size)).Max();
        for (var k = 0; k < free.Length; k++)
        {
            if (parts[k] <= Rounded * largest) path[free[k]] = 0;
        }

        var released = _table.Held[best];
        _isFree[released] = true;
        var (distance, _) = Follow(path, DistanceToFlat(path, slopes));
        if (double.IsInfinity(distance))
        {
            _isFree[released] = false;
            var all = Rates(path);
            Blamed = Enumerable.Range(0, _n).Where(i => all[i] != 0);
            return SimplexOutcome.Unbounded;
        }

        if (distance > 0 && !_cameBack.Contains(released))
        {
            _letGo.Clear();
            _cameBack.Clear();
        }

        _letGo.Add(released);
        _isStuck = distance == 0;
        return null;

        // when it moves, the slopes of the free ones change. So they move along, by just enough to keep them at 0
        double[] PathOf(int column)
        {
            var direction = -Math.Sign(slopes[column]);
            var path = Path(free, -direction * cholesky.Solve(bends * Moves([column]).Column(0)));
            path[column] = direction;
            return path;
        }
    }

    /// <summary>The column of a held variable that lowers the value if it moves off its limit, or -1.</summary>
    private int ChooseToLetGo(double[] slopes, double[] sizes, Func<int, double[]> pathOf)
    {
        var best = -1;
        for (var j = 0; j < _n; j++)
        {
            var v = _table.Held[j];
            if (_isFree[v] || Math.Abs(slopes[j]) <= Flat * sizes[j]) continue;
            if (slopes[j] < 0 ? _table.Values[v] >= _table.High[v] : _table.Values[v] <= _table.Low[v]) continue;

            // the steepest, or the first after a step that did not move, for the reason in Simplex
            var isNext = best < 0 || (_isStuck ? v < _table.Held[best] : Math.Abs(slopes[j]) > Math.Abs(slopes[best]));
            if (!isNext) continue;

            // one that came back may go round in a circle for a slope that is only rounding
            if (!_cameBack.Contains(v) || IsAboveRounding(slopes, pathOf(j))) best = j;
        }

        return best;
    }

    /// <summary>
    /// Inputs that are wrong by e change the slope along d by (H * d) . e, which is 0 where the value is flat.
    /// </summary>
    private bool IsAboveRounding(double[] slopes, double[] path)
    {
        var rounding = InputRounding();
        var bend = _hessian * Vector<double>.From(Rates(path).AsSpan(0, _n));
        var least = Enumerable.Range(0, _n).Sum(i => Math.Abs(bend[i]) * rounding[i]);
        return TensorPrimitives.Dot<double>(slopes, path) < -least;
    }

    /// <summary>How far to go along a path until its slope is 0, or infinity if it stays the same.</summary>
    private double DistanceToFlat(double[] path, double[] slopes)
    {
        // after a distance t the slope is slope + t * curvature
        var (curvature, size) = Curvature(path);
        if (curvature <= Rounded * size) return double.PositiveInfinity;

        return Math.Max(0, -TensorPrimitives.Dot<double>(slopes, path) / curvature);
    }

    /// <summary>d . H . d for the change d of the inputs along a path, and the size of its terms.</summary>
    private (double Curvature, double Size) Curvature(double[] path)
    {
        var d = Vector<double>.From(Rates(path).AsSpan(0, _n));
        var sizes = Vector<double>.Create(_n, i => Math.Abs(d[i]));
        return (d.Dot(_hessian * d), sizes.Dot(_hessianSizes * sizes));
    }

    /// <summary>
    /// Goes along a path for a distance, or until a variable meets a limit, and holds that one. If nothing stops it and
    /// the distance is infinite, it stays where it is.
    /// </summary>
    private (double Distance, bool IsStopped) Follow(double[] path, double distance)
    {
        var rates = Rates(path);
        var (first, limit) = (-1, 0.0);
        for (var v = 0; v < _n + _m; v++)
        {
            if (rates[v] == 0) continue;
            var next = rates[v] > 0 ? _table.High[v] : _table.Low[v];
            var distanceToNext = Math.Max(0, (next - _table.Values[v]) / rates[v]);
            if (distanceToNext < distance) (distance, first, limit) = (distanceToNext, v, next);
        }

        if (double.IsInfinity(distance)) return (distance, false);

        for (var v = 0; v < rates.Length; v++) _table.Values[v] += rates[v] * distance;
        if (first < 0) return (distance, false);

        // a sum takes the place of a free variable. The largest factor loses the fewest digits
        var row = Array.IndexOf(_table.Summed, first);
        if (row >= 0)
        {
            var factors = _table.Factors.Row(row).ToArray();
            var column = Enumerable.Range(0, _n).Where(j => path[j] != 0).MaxBy(j => Math.Abs(factors[j]));
            _isFree[_table.Held[column]] = false;
            _table.Swap(row, column);
        }

        _table.Values[first] = limit;
        _isFree[first] = false;
        if (_letGo.Contains(first)) _cameBack.Add(first);
        return (distance, true);
    }

    /// <summary>How much each input changes if a column of the table goes up by 1, for each of some columns.</summary>
    private Matrix<double> Moves(int[] columns)
    {
        var moves = new Matrix<double>(_n, columns.Length);
        for (var k = 0; k < columns.Length; k++)
        {
            if (_table.Held[columns[k]] < _n) moves[_table.Held[columns[k]], k] = 1;
        }

        for (var i = 0; i < _m; i++)
        {
            if (_table.Summed[i] >= _n) continue;
            for (var k = 0; k < columns.Length; k++) moves[_table.Summed[i], k] = _table.Factors[i, columns[k]];
        }

        return moves;
    }

    /// <summary>A path has an amount to move for each column of the table.</summary>
    private double[] Path(int[] columns, Vector<double> amounts)
    {
        var path = new double[_n];
        for (var k = 0; k < columns.Length; k++) path[columns[k]] = amounts[k];
        return path;
    }

    /// <summary>How much each variable changes along a path.</summary>
    private double[] Rates(double[] path)
    {
        var rates = new double[_n + _m + 1];
        for (var j = 0; j < _n; j++) rates[_table.Held[j]] = path[j];
        for (var i = 0; i <= _m; i++)
        {
            var factors = _table.Factors.Row(i);
            var least = SimplexTable.RoundedZero * Math.Abs(TensorPrimitives.MaxMagnitude(factors));
            var (sum, size) = (0.0, 0.0);
            for (var j = 0; j < _n; j++)
            {
                if (path[j] == 0 || Math.Abs(factors[j]) <= least) continue;
                sum += factors[j] * path[j];
                size += Math.Abs(factors[j] * path[j]);
            }

            // a constraint that is twice a held one does not move, and rounding must not make it meet its limit
            rates[_table.Summed[i]] = Math.Abs(sum) <= 10 * Rounded * size ? 0 : sum;
        }

        return rates;
    }

    /// <summary>How much the value changes for each 1 of each column of the table, and the size of its terms.</summary>
    private (double[] Slopes, double[] Sizes) Slopes()
    {
        var (gradient, sizes) = Gradient();
        return (AlongColumns(gradient, factor => factor), AlongColumns(sizes, Math.Abs));
    }

    /// <summary>H * x + c, the slope for each input alone.</summary>
    private (Vector<double> Gradient, Vector<double> Sizes) Gradient()
    {
        var x = Vector<double>.From(_table.Values.AsSpan(0, _n));
        var sizes = _hessianSizes * Vector<double>.Create(_n, i => Math.Abs(x[i]));
        return (_hessian * x + _costs, sizes + Vector<double>.Create(_n, i => Math.Abs(_costs[i])));
    }

    /// <summary>
    /// The rounding of each input that a constraint gives. If x is (3 - y) / 2 and y is 3, x may be 2e-16 and not 0,
    /// and where the slope of x is x / 5, that looks like a slope to follow.
    /// </summary>
    private Vector<double> InputRounding()
    {
        var rounding = new double[_n];
        foreach (var v in _table.Summed.Where(v => v < _n))
        {
            // a held constraint gives x to about 1e-16 of its largest term, divided by the factor of x
            double[] sizes = [.. _table.Held
                .Where(k => k >= _n && !_isFree[k] && _table.Rows[k - _n, v] != 0)
                .Select(k => Enumerable.Range(0, _n).Max(j => Math.Abs(_table.Rows[k - _n, j] * _table.Values[j]))
                    / Math.Abs(_table.Rows[k - _n, v]))];
            if (sizes.Length > 0) rounding[v] = 1e-15 * sizes.Min();
        }

        return Vector<double>.From(rounding);
    }

    /// <summary>From an amount for each input alone to one for each column, which moves several inputs.</summary>
    private double[] AlongColumns(Vector<double> amounts, Func<double, double> use)
    {
        var result = new double[_n];
        for (var j = 0; j < _n; j++)
        {
            if (_table.Held[j] < _n) result[j] = amounts[_table.Held[j]];
        }

        for (var i = 0; i < _m; i++)
        {
            if (_table.Summed[i] >= _n) continue;
            var factors = _table.Factors.Row(i);
            for (var j = 0; j < _n; j++) result[j] += use(factors[j]) * amounts[_table.Summed[i]];
        }

        return result;
    }

    private Vector<double> WithoutConstraints(Vector<double> gradient, double[] slopes)
    {
        var rest = gradient.ToArray();
        for (var j = 0; j < _n; j++)
        {
            if (_table.Held[j] >= _n && slopes[j] != 0)
                Entries.MultiplyAdd(_table.Rows.Row(_table.Held[j] - _n), -slopes[j], rest, rest);
        }

        return Vector<double>.From(rest);
    }

    /// <summary>Writes the table again, with inputs as the free variables. Two sums can be nearly the same.</summary>
    private bool Rebuild()
    {
        HashSet<int> toHold = [.. _table.Held.Where(v => !_isFree[v])];
        if (!_table.Rebuild(toHold)) return false;

        foreach (var v in _table.Held) _isFree[v] = !toHold.Contains(v);
        return true;
    }

    /// <summary>
    /// If every input is within its limits. Two constraints that are nearly the same only give an input to a few
    /// digits, and Refine mends that. So this is about an input that is further out.
    /// </summary>
    private bool IsInside()
    {
        var largest = Math.Abs(TensorPrimitives.MaxMagnitude<double>(_table.Values.AsSpan(0, _n)));
        return Enumerable.Range(0, _n).All(v => Math.Abs(_table.Values[v] - WithinLimits(v)) <= 1e-6 * largest);
    }

    private double WithinLimits(int v) => Math.Clamp(_table.Values[v], _table.Low[v], _table.High[v]);

    /// <summary>
    /// Goes back to a position that keeps every limit, as at the start: the simplex method stops at the first, because
    /// its table has no costs.
    /// </summary>
    private bool GoBackInside()
    {
        foreach (var v in _table.Held) _table.Values[v] = WithinLimits(v);
        return _table.Rebuild([.. _table.Held]) && new Simplex(_table).Solve() == SimplexOutcome.Optimal;
    }

    /// <summary>
    /// Checks the answer without the table. At the lowest point, the slope of each input is what the held constraints
    /// explain, unless the input is on a limit and the value only gets lower beyond it. These are the conditions of
    /// Karush, Kuhn and Tucker. H has no direction where it bends down, so they are a proof.
    /// </summary>
    private bool IsLowest()
    {
        if (!_table.Refine()) return false;

        var (gradient, sizes) = Gradient();
        var rest = WithoutConstraints(gradient, _slopes);

        // the inputs are only known to 1e-16 of the largest, so one that should be 0 can be 1e-17. This is what it does
        // to the slopes and the prices. Without it, a portfolio that is all in a deposit without risk was refused
        var known = 1e-15 * Math.Abs(TensorPrimitives.MaxMagnitude<double>(_table.Values.AsSpan(0, _n)));
        var inputRounding = Vector<double>.Create(_n, _ => known) + InputRounding();
        var rounding = _hessianSizes * inputRounding;
        var priceRounding = AlongColumns(rounding, Math.Abs);

        // two constraints that are nearly the same can have prices of 1e11 that cancel, and 1e-9 of those would hide
        // any slope. So beyond the largest slope of the inputs, only the last digits of the prices count
        var largest = TensorPrimitives.Max(sizes.AsSpan());
        var priced = new double[_n];
        for (var i = 0; i < _n; i++)
        {
            var least = rounding[i];
            for (var j = 0; j < _n; j++)
            {
                if (_table.Held[j] < _n) continue;
                var factor = Math.Abs(_table.Rows[_table.Held[j] - _n, i]);
                priced[i] += factor * Math.Abs(_slopes[j]);
                least += factor * priceRounding[j];
            }

            least += 1e-9 * sizes[i] + Math.Min(1e-9 * priced[i], 1e-8 * largest + 1e-14 * priced[i]);
            if (Math.Abs(rest[i]) <= least) continue;
            if (_table.Values[i] != (rest[i] > 0 ? _table.Low[i] : _table.High[i])) return false;
        }

        return PricesFitTheLimits(gradient - rest, sizes, priced, inputRounding);
    }

    /// <summary>
    /// A constraint only has a price on its limit (complementary slackness), so the prices times the sums are the
    /// prices times the limits. A huge price shows here if its sum is a little off the limit.
    /// </summary>
    private bool PricesFitTheLimits(
        Vector<double> explained, Vector<double> sizes, double[] priced, Vector<double> inputRounding)
    {
        var limits = 0.0;
        for (var j = 0; j < _n; j++)
        {
            if (_table.Held[j] >= _n) limits += _slopes[j] * _table.Values[_table.Held[j]];
        }

        // the rounding of each slope times its input, and of each input times its slope
        var rounding = _hessianSizes * inputRounding;
        var room = 0.0;
        for (var i = 0; i < _n; i++)
        {
            room += (1e-9 * sizes[i] + 1e-14 * priced[i]) * Math.Abs(_table.Values[i])
                + (sizes[i] + rounding[i] + priced[i]) * inputRounding[i];
        }

        var sums = explained.Dot(Vector<double>.From(_table.Values.AsSpan(0, _n)));
        return Math.Abs(sums - limits) <= room;
    }
}
