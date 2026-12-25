using System.Numerics;
using System.Runtime.InteropServices;

namespace Covary.Numerics.Optimization;

/// <summary>
/// Finds the lowest point of a quadratic program by a walk. It begins at a program whose answer is easy, and turns that
/// slowly into the caller's, with the right answer at every step.
/// </summary>
/// <remarks>
/// The least x^2 + y^2 - 2x - 6y with x + y at most 3, x and y at least 0. Hold x and y at 0. Their slopes are -2 and
/// -6, so both want to rise. But with higher costs it is the answer, and those come down as the distance d falls from 1
/// to 0. The limit comes down with them:
/// <para>cost of x = -2 + 3.1d, cost of y = -6 + 7.3d, limit = 3 + 1.2d</para>
/// <para>d = 0.822: the slope of y comes to 0. So y lets go, and is (6 - 7.3d) / 2 from here.</para>
/// <para>d = 0.645: the same for x, which is (2 - 3.1d) / 2.</para>
/// <para>d = 0.156: x + y = 4 - 5.2d meets 3 + 1.2d. So hold the sum on its limit, and give it a price p.</para>
/// <para>d = 0: x = (2 + p) / 2 and y = (6 + p) / 2 add up to 3, so p = -1, x = 0.5 and y = 2.5.</para>
/// An entry is an input or the sum of a constraint, and it is held on a limit or free. What is unknown is the price of
/// a held one and the value of a free one, and each is a straight line in d. The price of an input is the slope that is
/// left for it. Doubles walk until the last digits of the caller begin to decide, and pairs of doubles the rest.
/// <para>
/// An input without limits is pulled to 0 by a price that fades with d. While it is held it is 0, and it is let go when
/// its slope is more than the pull. So it does not run away where the value is flat.
/// </para>
/// </remarks>
internal sealed class Path<T> where T : struct,
    IAdditionOperators<T, T, T>, ISubtractionOperators<T, T, T>, IMultiplyOperators<T, T, T>,
    IDivisionOperators<T, T, T>, IUnaryNegationOperators<T, T>
{
    private static readonly bool IsPair = typeof(T) == typeof(DoubleDouble);

    // here pairs take over, at half the digits of a double. The limits of the caller are moved by less than 1e-9 then
    private const double Near = 1e-9;

    // beside the largest number of a column of the table, a smaller one is what rounding left of a 0
    private static readonly double Noise = IsPair ? 1e-22 : 1e-11;

    private readonly ScaledProgram _program;
    private readonly int _n; // inputs
    private readonly int _m; // constraints
    private readonly int _count; // entries

    // a sum that cancels to this share of its terms is 0. For pairs that is what the last digits of the caller can do
    private readonly double _same;

    // row i, column k: how much the unknown of entry i changes for each 1 of what is known of entry k
    private readonly T[] _table;

    private readonly bool[] _isHeld;
    private readonly bool[] _isHigh; // on its upper limit, or above 0 for an input without limits
    private readonly T[] _low;
    private readonly T[] _high;

    // the unknown of each entry is end + d * rate, and an end that is beyond a limit by less than its doubt may be on
    // it
    private readonly T[] _end;
    private readonly T[] _rate;
    private readonly double[] _doubts;

    // how far each limit and each cost is moved out at d = 1
    private readonly double[] _openLow;
    private readonly double[] _openHigh;
    private readonly double[] _openCosts;

    private readonly HashSet<string> _seen = [];
    private double _distance = 1;
    private WalkResult? _best;

    public Path(ScaledProgram program)
    {
        _program = program;
        (_n, _m) = (program.Inputs, program.Sums);
        _count = _n + _m;
        _same = IsPair ? Proof.Rounding(_n) : 1e-10;
        _table = new T[_count * _count];
        (_isHeld, _isHigh) = (new bool[_count], new bool[_count]);
        _low = [.. program.Low.Take(_count).Select(limit => Of(limit))];
        _high = [.. program.High.Take(_count).Select(limit => Of(limit))];
        (_end, _rate, _doubts) = (new T[_count], new T[_count], new double[_count]);
        (_openLow, _openHigh, _openCosts) = (new double[_count], new double[_count], new double[_n]);

        WriteTable();
        HoldInputs();
        OpenLimits();
    }

    /// <summary>Goes on in pairs from where a walk in doubles came near the end.</summary>
    /// <remarks>
    /// Its table is good enough to begin with, as each column is worked out again before it decides anything.
    /// </remarks>
    private Path(Path<double> quick) : this(quick._program)
    {
        _distance = Near;
        quick._isHeld.CopyTo(_isHeld, 0);
        quick._isHigh.CopyTo(_isHigh, 0);
        for (var i = 0; i < _table.Length; i++) _table[i] = Of(quick._table[i]);
        for (var k = 0; k < _count; k++) (_end[k], _rate[k]) = (Of(quick._end[k]), Of(quick._rate[k]));
    }

    // the easy program

    /// <summary>The table with every input held and every sum free: slopes are H x - A^T y, and sums are A x.</summary>
    private void WriteTable()
    {
        Array.Clear(_table);
        for (var i = 0; i < _n; i++)
        {
            for (var j = 0; j < _n; j++) At(i, j) = Of(_program.Hessian[i, j]);
        }

        for (var i = 0; i < _m; i++)
        {
            var row = _program.Row(i);
            for (var j = 0; j < _n; j++) (At(_n + i, j), At(j, _n + i)) = (Of(row[j]), Of(-row[j]));
        }
    }

    /// <summary>
    /// Holds each input on its limit nearest to 0, or at 0 if it has none. Beside a limit of -1e15, which only means
    /// that there is none, the other numbers would lose their digits.
    /// </summary>
    private void HoldInputs()
    {
        for (var j = 0; j < _n; j++)
        {
            _isHeld[j] = true;
            _isHigh[j] = !IsUnlimited(j) && Math.Abs(_program.High[j]) < Math.Abs(_program.Low[j]);
            _end[j] = Of(_program.Costs[j]);
            _doubts[j] = Rounded(_end[j], default);
        }

        for (var j = 0; j < _n; j++) Add(j, Known(j));
    }

    /// <summary>Moves limits and costs out until the first position is right, and each entry has room.</summary>
    private void OpenLimits()
    {
        for (var k = 0; k < _count; k++)
        {
            var at = Pair(_end[k]).High;
            var open = Uneven(k) * _program.Sizes[k];
            if (k >= _n)
            {
                _openLow[k] = Math.Max(0, _program.Low[k] - at) + open;
                _openHigh[k] = Math.Max(0, at - _program.High[k]) + open;
            }
            else if (IsUnlimited(k))
            {
                _openLow[k] = _openHigh[k] = Math.Abs(at) + open;
            }
            else if (!IsFixed(k))
            {
                // the limit that it is on stays, and its cost moves, so that the slope pushes it there
                _openCosts[k] = _isHigh[k] ? -Math.Max(0, at) - open : Math.Max(0, -at) + open;
                _rate[k] = Of(_openCosts[k]);
                (_isHigh[k] ? _openLow : _openHigh)[k] = Uneven(k + _count) * _program.Lengths[k];
            }
        }

        // if limits closed in step, many could be met at once. Multiples of the golden ratio are spread most evenly, so
        // each step has one entry to move
        static double Uneven(int k) => 1 + (k + 1) * 0.6180339887498949 % 1;
    }

    // what is known, and how much room is left

    private bool IsUnlimited(int k) =>
        k < _n && double.IsInfinity(_program.Low[k]) && double.IsInfinity(_program.High[k]);

    /// <summary>Whether an input can only have one value. It is held for ever.</summary>
    private bool IsFixed(int k) => k < _n && _program.Low[k] == _program.High[k];

    /// <summary>The value of a held entry, and the price of a free one.</summary>
    private Line Known(int k)
    {
        // the pull on an input without limits is a slope, against the side that it is on
        if (IsUnlimited(k)) return _isHeld[k] ? default : new(default, Of(_isHigh[k] ? -_openHigh[k] : _openLow[k]));
        if (!_isHeld[k]) return default;

        return _isHigh[k] ? new(_high[k], Of(_openHigh[k])) : new(_low[k], Of(-_openLow[k]));
    }

    private Line Unknown(int k) => new(_end[k], _rate[k]);

    /// <summary>
    /// What must not fall below 0 on one side of an entry: the way to its limit, or the size of its price. Null if
    /// nothing has to hold there.
    /// </summary>
    private Line? Room(int k, bool isAbove)
    {
        if (IsFixed(k)) return null;

        var unknown = WayOut(k, isAbove) > 0 ? Unknown(k) : -Unknown(k);
        if (_isHeld[k] && IsUnlimited(k)) return unknown + new Line(default, Of(_openLow[k])); // slope and pull
        if (_isHeld[k] || IsUnlimited(k)) return isAbove == _isHigh[k] ? unknown : null;
        if (double.IsInfinity((isAbove ? _program.High : _program.Low)[k])) return null;

        return isAbove
            ? unknown + new Line(_high[k], Of(_openHigh[k]))
            : unknown + new Line(-_low[k], Of(_openLow[k]));
    }

    /// <summary>1 if a larger unknown makes more of that room, and -1 if it makes less.</summary>
    private int WayOut(int k, bool isAbove) => isAbove == IsUnlimited(k) ? 1 : -1;

    // the walk

    /// <summary>
    /// Whether a walk in doubles has come so near to the end that the last digits of the caller decide. Doubles do not
    /// have them.
    /// </summary>
    public bool IsNear { get; private set; }

    /// <summary>
    /// The same walk from there on, in pairs. Returns null if doubles have lost their way: then the entries that they
    /// hold are not those of the lowest point at that distance, and a walk from there would end anywhere.
    /// </summary>
    public static Path<DoubleDouble>? GoOn(Path<double> quick)
    {
        var walk = new Path<DoubleDouble>(quick);

        return walk.Refresh() && walk.IsRight() ? walk : null;
    }

    /// <summary>Whether no entry is out of room at the distance of now.</summary>
    private bool IsRight() => Enumerable.Range(0, _count).All(k => Sides.All(isAbove =>
        Room(k, isAbove) is not { } room || Pair(room.At(Of(_distance))).High >= -Doubt(k)));

    /// <summary>Walks to d = 0, or for doubles until they are near. Returns null if nothing is proved.</summary>
    public WalkResult? Go()
    {
        // each step leaves a set of held entries for good, and most programs need about one for each entry
        for (var step = 0; step < 10 * _count + 50; step++)
        {
            if (IsPair && !Refresh()) return _best;

            var (next, isAbove, distance) = FindNext();
            if (distance < Near)
            {
                IsNear = true;
                if (!IsPair) return null;

                // any set of held entries can be the one from here on. The last that is proved is the closest
                Keep(Round());
                if (next < 0 && _best is null) (next, isAbove, distance) = FindNext(ignoresDoubts: true);
                if (next < 0) return _best;
            }

            // what is held settles the position. So the same set again would go round for ever
            _distance = distance;
            if (IsPair && !_seen.Add(Held())) return _best;
            if (!Move(next, isAbove)) return _best;
        }

        return _best;
    }

    /// <summary>Which entries are held, and on which side.</summary>
    private string Held() => string.Concat(Enumerable.Range(0, _count).Select(k =>
        _isHeld[k] ? _isHigh[k] ? 'h' : 'l' : _isHigh[k] && IsUnlimited(k) ? '+' : '-'));

    /// <summary>
    /// Keeps the later of two answers. But prices or inputs that are 100 times larger only cancel, and lose their last
    /// digits by that: 1e11 and -1e11 for two constraints that are nearly the same, where 1 and 0 are as right.
    /// </summary>
    private void Keep(WalkResult? answer)
    {
        if (answer is null) return;
        var onlyCancels = _best is not null
            && (answer.Steepness > 100 * _best.Steepness || answer.Width > 100 * _best.Width);
        if (!onlyCancels) _best = answer;
    }

    /// <summary>
    /// The entry that runs out of room first as d falls, or -1. One that is out of room by less than its doubt does not
    /// count, unless the doubts are ignored.
    /// </summary>
    private (int Entry, bool IsAbove, double Distance) FindNext(bool ignoresDoubts = false)
    {
        var (next, side, last) = (-1, false, -1.0);
        for (var k = 0; k < _count; k++)
        {
            foreach (var isAbove in Sides)
            {
                if (Room(k, isAbove) is not { } room) continue;
                var (end, rate) = (Pair(room.End), Pair(room.Rate));
                if (end.High >= (ignoresDoubts ? 0 : -Doubt(k))) continue;

                var distance = rate.High <= 0 ? _distance : Math.Min(_distance, (-end / rate).High);
                if (distance > last) (next, side, last) = (k, isAbove, distance);
            }
        }

        return (next, side, last);
    }

    private static readonly bool[] Sides = [false, true];

    /// <summary>How far an entry may be out of room by rounding alone.</summary>
    private double Doubt(int k)
    {
        // where the value hardly bends, a last digit of a slope moves an input far, so its own doubt can be larger than
        // what it is out of room by. Pairs have the digits to go on: 1e-29 is a last digit of its length or width
        if (_isHeld[k] || !IsPair) return _doubts[k];
        return 1e-29 * (k < _n ? _program.Lengths[k] : _program.Sizes[k]);
    }

    /// <summary>Lets entry k go, or holds it. Returns false if the walk ends here.</summary>
    private bool Move(int k, bool isAbove)
    {
        if (FindColumn(k) is not { } column) return false;
        if (column.Bend > 0 && !column.IsMix)
        {
            Turn(k, isAbove);
            return true;
        }

        // the value is straight along the way of k, or its limit is a mix of the held ones. So another entry has to
        // give way, unless k comes to its other side before
        var way = WayOut(k, isAbove);
        var (other, side, far) = FirstToGiveWay(k, column.Numbers, way);
        if (WidthOf(k) is { } width && (other < 0 || Pair(width - far).High < 0))
        {
            var before = Known(k);
            _isHigh[k] = !_isHigh[k];
            Add(k, Known(k) - before);
            return true;
        }

        if (other >= 0) return Exchange(k, isAbove, other, side);
        if (!IsPair) return false;
        if (!_isHeld[k] && Settle(k, column.Numbers, way)) return true;
        if (column.Bend > 0) // nothing gives way for it, so hold it beside the others
        {
            Turn(k, isAbove);
            return true;
        }

        _best ??= Stuck(k, column.Numbers, way);
        return false;
    }

    /// <summary>
    /// The entry whose room is used up first if the unknown side of k moves, and how far k comes until then.
    /// </summary>
    private (int Entry, bool IsAbove, T Far) FirstToGiveWay(int k, T[] column, int way)
    {
        var (first, side, far) = (-1, false, default(T));
        var noise = Noise * Largest(column);
        for (var i = 0; i < _count; i++)
        {
            if (i == k || _isHeld[i] == _isHeld[k]) continue;
            foreach (var isAbove in Sides)
            {
                var speed = -way * WayOut(i, isAbove) * Pair(column[i]).High;
                if (speed <= noise || Room(i, isAbove) is not { } room) continue;

                var until = room.At(Of(_distance)) / Of(speed);
                if (Pair(until).High < 0) until = default;
                if (first < 0 || Pair(until - far).High < 0) (first, side, far) = (i, isAbove, until);
            }
        }

        return (first, side, far);
    }

    /// <summary>
    /// How far it is from one limit of a held entry to the other, or null if there is no other. For a free input
    /// without limits it is the change of the pull, where it goes from one side of 0 to the other.
    /// </summary>
    private T? WidthOf(int k)
    {
        if (_isHeld[k] == IsUnlimited(k)) return null;
        var width = Of(_distance) * Of(_openLow[k] + _openHigh[k]);
        if (!_isHeld[k]) return width;

        return double.IsInfinity((_isHigh[k] ? _program.Low : _program.High)[k]) ? null : width + (_high[k] - _low[k]);
    }

    // is a number of a column 0, or only small?

    /// <summary>What entry k does to the others, or null if rounding has grown too large to say.</summary>
    /// <param name="Numbers">How the unknown of each entry changes for each 1 of what is known of k.</param>
    /// <param name="Bend">How much the value bends along that way.</param>
    /// <param name="IsMix">Whether the limit that k meets nearly follows from the held ones.</param>
    private readonly record struct Column(T[] Numbers, double Bend, bool IsMix);

    private Column? FindColumn(int k) => TryColumn(k) ?? (Rebuild() && Renew() ? TryColumn(k) : null);

    private Column? TryColumn(int k)
    {
        if (WorkOut(k) is not { } raw) return null;

        var clean = (T[])raw.Clone();
        var isNew = true;
        if (_isHeld[k]) CleanSums(k, raw, clean);
        else isNew = CleanSlopes(k, raw, clean);

        var bend = isNew ? BendAlong(k, raw) : default;
        if (SizeOf(bend) > 0)
        {
            // the table has the same bend, unless rounding has grown. Doubles have nothing else to see that by, and
            // where they lose their way, pairs have to go all of it, which takes much longer
            if (!IsPair && SizeOf(At(k, k) - bend) > 1e-3 * SizeOf(bend)) return null;
            At(k, k) = bend;
        }

        return new(clean, SizeOf(bend), !Counts(k, raw));
    }

    /// <summary>
    /// For an entry k that lets go: the free sums that it does not change, but for rounding, are 0 in its column. With
    /// x - y held, x lets go of 0 and takes y with it, so 3x - 3y stays as it is.
    /// </summary>
    private void CleanSums(int k, T[] raw, T[] clean)
    {
        // how far the inputs move, and what the rounding of the table adds to each
        var steps = new double[_n];
        for (var j = 0; j < _n; j++) steps[j] = j == k ? 1 : _isHeld[j] ? 0 : SizeOf(raw[j]);
        var rounding = Noise * Math.Max(1, steps.Max()) / _same;

        for (var i = 0; i < _m; i++)
        {
            if (_isHeld[_n + i]) continue;
            var row = _program.Row(i);
            var size = 0.0;
            for (var j = 0; j < _n; j++) size += Math.Abs(row[j]) * (steps[j] + rounding);
            if (SizeOf(raw[_n + i]) <= _same * size) clean[_n + i] = default;
        }
    }

    /// <summary>
    /// The same for the slopes, as the prices of k and of the held sums change them. Returns false if no slope of a
    /// free input is left. Then the limit of k is a mix of the held ones, and their prices can take the place of its
    /// own.
    /// </summary>
    private bool CleanSlopes(int k, T[] raw, T[] clean)
    {
        var (slopes, doubts) = SlopesOf(k, raw);
        for (var j = 0; j < _n; j++)
        {
            if (SizeOf(slopes[j]) <= doubts[j]) clean[j] = default;
        }

        // 7x + y at most 4 is 1/3 of 21x + 3y at least 15, but for a last digit. A third held sum mends that digit, and
        // then it seems to have a part in the conflict. So see if the others do without it
        var mix = (T[])raw.Clone();
        for (var i = _n; i < _count; i++)
        {
            var doubt = 0.0;
            for (var j = 0; j < _n; j++) doubt += _isHeld[j] ? 0 : SizeOf(At(i, j)) * doubts[j];
            if (_isHeld[i] && SizeOf(raw[i]) <= doubt) mix[i] = default;
        }

        if (!IsMix(SlopesOf(k, mix))) return !IsMix((slopes, doubts));
        for (var i = 0; i < _count; i++)
        {
            if (i < _n != _isHeld[i]) clean[i] = i < _n ? default : mix[i];
        }

        return false;

        bool IsMix((T[] Slopes, double[] Doubts) left) =>
            Enumerable.Range(0, _n).All(j => _isHeld[j] || SizeOf(left.Slopes[j]) <= left.Doubts[j]);
    }

    /// <summary>What a price of 1 for k and those of the held sums leave of each slope, and its rounding.</summary>
    private (T[] Slopes, double[] Doubts) SlopesOf(int k, T[] prices)
    {
        var largest = 1.0;
        for (var i = _n; i < _count; i++)
        {
            if (_isHeld[i]) largest = Math.Max(largest, SizeOf(prices[i]));
        }

        var rounding = Noise * largest / _same;
        var (slopes, doubts) = (new T[_n], new double[_n]);
        for (var j = 0; j < _n; j++)
        {
            slopes[j] = k >= _n ? Of(_program.Row(k - _n)[j]) : j == k ? Of(1) : default;
            var size = SizeOf(slopes[j]);
            for (var i = 0; i < _m; i++)
            {
                var factor = _program.Row(i)[j];
                if (!_isHeld[_n + i] || factor == 0) continue;
                var term = Of(factor) * prices[_n + i];
                slopes[j] += term;
                size += SizeOf(term) + Math.Abs(factor) * rounding;
            }

            doubts[j] = _same * size;
        }

        return (slopes, doubts);
    }

    /// <summary>
    /// False if a free input that meets its limit does not count in any held sum, because the other free inputs have to
    /// move by so much more. Without it the held sums are a mix of each other, so one of those should give way.
    /// </summary>
    private bool Counts(int k, T[] raw)
    {
        if (!IsPair || _isHeld[k] || k >= _n) return true;

        var isInSum = false;
        for (var i = 0; i < _m; i++)
        {
            var row = _program.Row(i);
            if (!_isHeld[_n + i] || row[k] == 0) continue;

            isInSum = true;
            var size = 0.0;
            for (var j = 0; j < _n; j++)
            {
                if (!_isHeld[j]) size += Math.Abs(row[j]) * SizeOf(raw[j]);
            }

            if (Math.Abs(row[k]) * SizeOf(raw[k]) > _same * size) return true;
        }

        return !isInSum;
    }

    /// <summary>
    /// How much the value bends along the way of entry k. It is a sum of squares, so it is 0 only where each of them
    /// cancels, and rounding cannot take it below 0.
    /// </summary>
    private T BendAlong(int k, T[] raw)
    {
        var way = new T[_n];
        for (var j = 0; j < _n; j++) way[j] = j == k && _isHeld[k] ? Of(1) : _isHeld[j] ? default : raw[j];

        var bend = default(T);
        var least = Noise * Largest(way);
        foreach (var (factors, rounding) in _program.Squares)
        {
            var (sum, noise) = (default(T), 0.0);
            for (var j = 0; j < _n; j++)
            {
                noise += rounding[j] * SizeOf(way[j]);
                if (factors[j].High == 0) continue;
                var term = Of(factors[j]) * way[j];
                sum += term;
                noise += least * Math.Abs(factors[j].High);
            }

            if (SizeOf(sum) > noise) bend += sum * sum;
        }

        return bend;
    }

    // the two moves

    /// <summary>Entry k alone lets go, or is held on the given side.</summary>
    private void Turn(int k, bool isAbove)
    {
        var (known, unknown) = (Known(k), Unknown(k));
        Flip(k, isAbove);

        // what was unknown is known now, and has to come to that value
        var change = (Known(k) - unknown) / At(k, k);
        Add(k, change);
        SetUnknown(k, known, change);
        Pivot(k, k);
    }

    /// <summary>
    /// One of k and l lets go, and the other is held in its place. Alone each would have a bend of 0, so both move at
    /// once, and that is two equations. Returns false if rounding has made them one.
    /// </summary>
    private bool Exchange(int k, bool isAboveK, int l, bool isAboveL)
    {
        if (IsPair && WorkOut(l) is null) return false;
        var (kk, kl, lk, ll) = (At(k, k), At(k, l), At(l, k), At(l, l));
        var determinant = kk * ll - kl * lk;
        if (SizeOf(kl) == 0 || SizeOf(determinant) is 0 or not < double.PositiveInfinity) return false;

        var (knownK, knownL, unknownK, unknownL) = (Known(k), Known(l), Unknown(k), Unknown(l));
        Flip(k, isAboveK);
        Flip(l, isAboveL);
        var (offK, offL) = (Known(k) - unknownK, Known(l) - unknownL);
        var changeK = (offK * ll - offL * kl) / determinant;
        var changeL = (offL * kk - offK * lk) / determinant;

        Add(k, changeK);
        Add(l, changeL);
        SetUnknown(k, knownK, changeK);
        SetUnknown(l, knownL, changeL);
        Swap(k, l);
        return true;
    }

    private void Flip(int k, bool isAbove) => (_isHeld[k], _isHigh[k]) = (!_isHeld[k], isAbove);

    /// <summary>What was known of entry k is unknown now, and has just changed.</summary>
    private void SetUnknown(int k, Line known, Line change)
    {
        (_end[k], _rate[k]) = known + change;
        _doubts[k] = Rounded(known.End, change.End);
    }

    /// <summary>Changes what is known of entry k, and with it every unknown.</summary>
    private void Add(int k, Line change)
    {
        for (var i = 0; i < _count; i++)
        {
            var factor = At(i, k);
            if (SizeOf(factor) == 0) continue;

            var end = factor * change.End;
            _end[i] += end;
            _rate[i] += factor * change.Rate;
            _doubts[i] = Math.Max(_doubts[i], Rounded(end, _end[i]));
        }
    }

    // a few steps, each with the last digits of its terms. Pairs work their doubts out again after each move
    private static double Rounded(T a, T b) => 16 * Proof.LastDigit * (SizeOf(a) + SizeOf(b));

    /// <summary>
    /// Makes the unknown of a row known, and what is known of a column unknown, as in the simplex method: y = p * x +
    /// rest gives x = y / p - rest / p, and that goes into every other row.
    /// </summary>
    private void Pivot(int row, int column)
    {
        var solved = Row(row);
        var pivot = solved[column];
        for (var j = 0; j < _count; j++)
        {
            if (SizeOf(solved[j]) != 0) solved[j] = -(solved[j] / pivot);
        }

        solved[column] = default;
        for (var i = 0; i < _count; i++)
        {
            var other = Row(i);
            var factor = other[column];
            if (i == row || SizeOf(factor) == 0) continue;

            other[column] = default;
            MultiplyAdd(solved, factor, other);
            other[column] = factor / pivot;
        }

        solved[column] = Of(1) / pivot;
    }

    /// <summary>Makes the unknowns of k and l known, by the numbers that they have for each other.</summary>
    private void Swap(int k, int l)
    {
        Pivot(k, l);
        Pivot(l, k);

        // row k now has what belongs to l, and the same goes for the columns
        for (var j = 0; j < _count; j++) (At(k, j), At(l, j)) = (At(l, j), At(k, j));
        for (var i = 0; i < _count; i++) (At(i, k), At(i, l)) = (At(i, l), At(i, k));
    }

    private static void MultiplyAdd(ReadOnlySpan<T> x, T factor, Span<T> sum)
    {
        if (!IsPair)
        {
            var doubles = MemoryMarshal.Cast<T, double>(sum);
            Entries.MultiplyAdd(MemoryMarshal.Cast<T, double>(x), Pair(factor).High, doubles, doubles);
            return;
        }

        for (var j = 0; j < sum.Length; j++)
        {
            if (SizeOf(x[j]) != 0) sum[j] += factor * x[j];
        }
    }

    // the same numbers again from the rows of the caller, in pairs

    /// <summary>Works out every price and value again, with a new table if the old one is too far off for it.</summary>
    private bool Refresh() => Renew() || Rebuild() && Renew();

    private bool Renew() =>
        Refine(_end, k => Known(k).End, _program.Costs, _program.Hessian, _program.Sizes, _doubts)
        && Refine(_rate, k => Known(k).Rate, _openCosts, _program.Hessian, _program.Sizes);

    /// <summary>Builds the table again from the start, with the largest pivots first.</summary>
    private bool Rebuild()
    {
        WriteTable();
        var open = Solved().ToList();
        while (open.Count > 0)
        {
            var one = open.MaxBy(i => SizeOf(At(i, i)));
            var (alone, both) = (SizeOf(At(one, one)), 0.0);
            var (k, l) = (one, one);
            foreach (var i in open)
            {
                foreach (var j in open)
                {
                    // the two are equal but for rounding. If that is all that is left, one of them can be 0
                    var size = Math.Min(SizeOf(At(i, j)), SizeOf(At(j, i)));
                    if (i < j && size > both) (k, l, both) = (i, j, size);
                }
            }

            if (alone == 0 && both == 0) return false; // the held sums are a mix of each other

            // (1 + sqrt(17)) / 8 = 0.64 is the choice of Bunch and Parlett (1971) between one pivot and two. By it the
            // numbers of the table grow least
            if (alone >= 0.64 * both)
            {
                Pivot(one, one);
                open.Remove(one);
            }
            else
            {
                Swap(k, l);
                open.Remove(k);
                open.Remove(l);
            }
        }

        return true;
    }

    /// <summary>
    /// The free inputs and the held sums. Their values and prices are what has to be solved for, and every other
    /// unknown is a sum of products with those.
    /// </summary>
    private IEnumerable<int> Solved() => Enumerable.Range(0, _count).Where(IsSolved);

    private bool IsSolved(int k) => k < _n != _isHeld[k];

    /// <summary>A column of the table. In pairs it is worked out again, and written back. Null if that fails.</summary>
    private T[]? WorkOut(int k)
    {
        var column = new T[_count];
        for (var i = 0; i < _count; i++) column[i] = At(i, k);
        if (!IsPair) return column.All(number => double.IsFinite(Pair(number).High)) ? column : null;

        var none = new double[_n];
        if (!Refine(column, i => Of(i == k ? 1 : 0), none, _program.Hessian, SizesOfRows(k, column))) return null;

        // the table is symmetric, but for a sign between a held entry and a free one
        for (var i = 0; i < _count; i++)
        {
            At(i, k) = column[i];
            if (i != k) At(k, i) = _isHeld[i] == _isHeld[k] ? column[i] : -column[i];
        }

        return column;
    }

    /// <summary>What the last digits of the table can make of each row, if column k is worked out by it.</summary>
    private double[] SizesOfRows(int k, T[] column)
    {
        var sizes = new double[_count];
        sizes[k] = 1;
        foreach (var i in Solved()) sizes[i] = SizeOf(column[i]) + Noise * Largest(Row(i));

        var rows = new double[_count];
        for (var j = 0; j < _n; j++)
        {
            for (var q = 0; q < _n; q++) rows[j] += Math.Abs(_program.Hessian[j, q].High) * sizes[q];
            for (var i = 0; i < _m; i++)
            {
                var factor = Math.Abs(_program.Row(i)[j]);
                rows[j] += factor * sizes[_n + i];
                rows[_n + i] += factor * sizes[j];
            }
        }

        return rows;
    }

    /// <summary>
    /// Works the unknowns out from the rows of the caller: see what is still missing, send it through the table, and
    /// take it away. So the table only has to be roughly right. Returns false if it is not.
    /// </summary>
    /// <remarks>
    /// The sizes say how large the terms of each row can be, where those at the answer are small. The doubts, if given,
    /// get how far each unknown can still be off.
    /// </remarks>
    private bool Refine(
        T[] unknowns,
        Func<int, T> known,
        double[] costs,
        DoubleDouble[,] hessian,
        double[] sizes,
        double[]? doubts = null)
    {
        var x = new DoubleDouble[_n];
        var y = new DoubleDouble[_m];
        for (var j = 0; j < _n; j++) x[j] = Pair(IsSolved(j) ? unknowns[j] : known(j));
        for (var i = 0; i < _m; i++) y[i] = Pair(IsSolved(_n + i) ? unknowns[_n + i] : known(_n + i));

        int[] solved = [.. Solved()];
        var missing = new DoubleDouble[solved.Length];
        var off = new double[solved.Length];
        var before = double.PositiveInfinity;
        for (var round = 0; ; round++)
        {
            // each round takes away most of what is missing, until only rounding is left. The first may not, if it
            // begins with less than that
            var worst = FindMissing();
            if (!double.IsFinite(worst)) return false;
            if (worst == 0 || round > 1 && worst > before / 2)
            {
                // with 10 of the 32 digits gone, the table was too far off
                if (worst > 1e10) return false;
                break;
            }

            before = worst;
            foreach (var k in solved)
            {
                var change = default(DoubleDouble);
                for (var r = 0; r < solved.Length; r++)
                {
                    if (missing[r].High != 0) change += Pair(At(k, solved[r])) * missing[r];
                }

                if (k < _n) x[k] -= change;
                else y[k - _n] -= change;
            }
        }

        for (var k = 0; k < _count; k++)
        {
            var row = RowAt(k, x, y, costs, hessian);
            var unknown = !IsSolved(k) ? row.Sum : k < _n ? x[k] : y[k - _n];
            unknowns[k] = Of(unknown);
            if (doubts is null) continue;

            doubts[k] = Digits(row.Size + Math.Abs(unknown.High));
            for (var r = 0; r < solved.Length; r++) doubts[k] += SizeOf(At(k, solved[r])) * off[r];
        }

        return true;

        // how far each row is from what is known of it, and the largest of that in last digits
        double FindMissing()
        {
            var worst = 0.0;
            for (var r = 0; r < solved.Length; r++)
            {
                var row = RowAt(solved[r], x, y, costs, hessian);
                var wanted = Pair(known(solved[r]));
                missing[r] = row.Sum - wanted;

                var miss = Math.Abs(missing[r].High);
                var size = row.Size + Math.Abs(wanted.High);
                off[r] = Digits(size) + 2 * miss;
                if (miss != 0) worst = Math.Max(worst, miss / Digits(size + sizes[solved[r]])); // NaN stays NaN
            }

            return worst;
        }
    }

    /// <summary>What rounding leaves of a sum over a row whose terms have this size.</summary>
    private double Digits(double size) => (_count + 2) * DoubleDouble.LastDigit * size;

    /// <summary>The slope that is left for an input, or the sum of a constraint.</summary>
    private Total RowAt(int k, DoubleDouble[] x, DoubleDouble[] y, double[] costs, DoubleDouble[,] hessian)
    {
        var total = new Total();
        if (k >= _n)
        {
            var row = _program.Row(k - _n);
            for (var j = 0; j < _n; j++) total.Add(row[j], x[j]);
            return total;
        }

        total.Add(costs[k], 1);
        for (var j = 0; j < _n; j++) total.Add(hessian[k, j], x[j]);
        for (var i = 0; i < _m; i++) total.Add(-_program.Row(i)[k], y[i]);
        return total;
    }

    // the ends of the walk

    /// <summary>
    /// Limits can conflict by their last digits alone, as 2.2 - 1.9 - 0.3 is 3e-16. Then this moves each by its share
    /// of that, beside its own terms, and the walk goes on. The proof still asks for the limits of the caller.
    /// </summary>
    private bool Settle(int k, T[] column, int way)
    {
        if (Room(k, way < 0) is not { } room) return false;

        var factors = FactorsOf(k, column, way);
        var at = Position();
        var terms = new double[_m];
        var size = 0.0;
        for (var i = 0; i < _m; i++)
        {
            if (factors[i].High == 0) continue;
            var row = _program.Row(i);
            terms[i] = SizeOf((factors[i].High > 0 ? _low : _high)[_n + i]);
            for (var j = 0; j < _n; j++) terms[i] += Math.Abs(row[j] * at[j]);
            size += Math.Abs(factors[i].High) * terms[i];
        }

        var share = -Pair(room.End) / size;
        if (!(share.High > 0 && share.High <= Proof.Rounding(_n))) return false;

        for (var i = 0; i < _m; i++)
        {
            if (factors[i].High == 0) continue;
            var entry = _n + i;
            var moved = Of(share * terms[i]);
            if (factors[i].High > 0) _low[entry] -= moved;
            else _high[entry] += moved;
        }

        _seen.Clear();
        return true;
    }

    /// <summary>
    /// Nothing gives way for entry k. Its column says why: the constraints that conflict, or a way down without end.
    /// </summary>
    private WalkResult? Stuck(int k, T[] column, int way)
    {
        if (!_isHeld[k])
        {
            var conflict = Proof.ConflictOf(_program, FactorsOf(k, column, way), Position());
            return conflict is null ? null : new(SimplexOutcome.Infeasible, conflict);
        }

        var direction = new DoubleDouble[_n];
        for (var j = 0; j < _n; j++)
        {
            if (j == k) direction[j] = way;
            else if (!_isHeld[j]) direction[j] = Pair(column[j]) * way;
        }

        var falling = Proof.WayDownOf(_program, direction, out var isFlat);
        return falling is null ? null : new(SimplexOutcome.Unbounded, falling, isFlat);
    }

    /// <summary>
    /// How often to add each constraint to see that the limit of k conflicts with the held ones. The prices of those
    /// change by that for each 1 of the price of k.
    /// </summary>
    private DoubleDouble[] FactorsOf(int k, T[] column, int way)
    {
        var factors = new DoubleDouble[_m];
        var noise = Noise * Largest(column);
        for (var i = 0; i < _m; i++)
        {
            var entry = _n + i;
            if (entry == k) factors[i] = way;
            else if (_isHeld[entry] && SizeOf(column[entry]) > noise) factors[i] = Pair(column[entry]) * way;

            var limit = factors[i].High > 0 ? _program.Low[entry] : _program.High[entry];
            if (double.IsInfinity(limit)) factors[i] = default;
        }

        return factors;
    }

    /// <summary>Where the inputs are now, and within their limits.</summary>
    private double[] Position() => [.. Enumerable.Range(0, _n).Select(j =>
        Math.Clamp(Pair(_isHeld[j] ? Known(j).End : _end[j]).High, _program.Low[j], _program.High[j]))];

    /// <summary>The answer for the entries that are held now, if it is proved.</summary>
    private WalkResult? Round()
    {
        // the walk leaves out bends that are only rounding. The answer has them, unless it cannot be worked out with
        // them. The proof always has them
        if (!ReferenceEquals(_program.Hessian, _program.Given))
        {
            var end = (T[])_end.Clone();
            if (Refine(end, k => Known(k).End, _program.Costs, _program.Given, _program.Sizes)
                && Round(end) is { } answer) return answer;
        }

        return Round(_end);
    }

    /// <summary>
    /// Rounds what is unknown and asks for a proof. An input that is nothing beside its length is 0, or on its limit,
    /// and a price below its doubt is 0. Where a constraint has only such inputs, that is too much. And where rounding
    /// has grown, it is too little for the inputs. All three are proved in the same way.
    /// </summary>
    private WalkResult? Round(T[] unknowns)
    {
        var nothing = (double[])_doubts.Clone();
        for (var j = 0; j < _n; j++) nothing[j] = 1e-26 * _program.Lengths[j];

        return Round(unknowns, nothing) ?? Round(unknowns, new double[_count]) ?? Round(unknowns, _doubts)
            ?? Round(unknowns, WithoutLastPrices(nothing));
    }

    /// <summary>
    /// The same, where a price is also 0 if no input feels it by more than its last digit. Two costs in a ratio of 0.3
    /// and 0.1 leave a price of 3e-18 in place of 0, and that is all there is of the slope of an input without costs.
    /// </summary>
    private double[] WithoutLastPrices(double[] nothing)
    {
        var all = (double[])nothing.Clone();
        for (var i = 0; i < _m; i++)
        {
            var row = _program.Row(i);
            var least = double.PositiveInfinity;
            for (var j = 0; j < _n; j++)
            {
                if (row[j] != 0) least = Math.Min(least, _program.Steepest[j] / Math.Abs(row[j]));
            }

            all[_n + i] = Math.Max(all[_n + i], Proof.LastDigit * least);
        }

        return all;
    }

    private WalkResult? Round(T[] unknowns, double[] nothing)
    {
        var x = new DoubleDouble[_n];
        for (var j = 0; j < _n; j++)
        {
            x[j] = Pair(_isHeld[j] ? Known(j).End : unknowns[j]);
            if (_isHeld[j]) continue;

            var (low, high) = (_program.Low[j], _program.High[j]);
            foreach (var at in new[] { 0, low, high })
            {
                if (at >= low && at <= high && Math.Abs((x[j] - at).High) <= nothing[j]) x[j] = at;
            }

            if (x[j].High < low) x[j] = low;
            if (x[j].High > high) x[j] = high;
        }

        var y = new DoubleDouble[_m];
        for (var i = 0; i < _m; i++)
        {
            var entry = _n + i;
            var price = Pair(unknowns[entry]);
            var isWrongWay = _program.Low[entry] != _program.High[entry] && price.High > 0 == _isHigh[entry];
            var isNothing = Math.Abs(price.High) <= nothing[entry] || !IsFelt(i, price.High);
            if (_isHeld[entry] && !isWrongWay && !isNothing) y[i] = price;
        }

        return Proof.FaultOf(_program, x, y) is null ? new(_program, x, y) : null;
    }

    /// <summary>
    /// Whether a price can change any slope at all. Without costs a price can be 1e-323 in place of 0, and so near to
    /// the least double nothing has digits to check.
    /// </summary>
    private bool IsFelt(int constraint, double price)
    {
        var row = _program.Row(constraint);
        for (var j = 0; j < _n; j++)
        {
            if (Math.Abs(row[j] * price) > 1e-45 * _program.Steepest[j]) return true;
        }

        return false;
    }

    // numbers of either kind

    private ref T At(int row, int column) => ref _table[row * _count + column];

    private Span<T> Row(int row) => _table.AsSpan(row * _count, _count);

    private static T Of(DoubleDouble value) => IsPair ? (T)(object)value : (T)(object)value.High;

    private static DoubleDouble Pair(T value) => IsPair ? (DoubleDouble)(object)value : (double)(object)value;

    private static double SizeOf(T value) => Math.Abs(Pair(value).High);

    private static double Largest(ReadOnlySpan<T> values)
    {
        var largest = 0.0;
        foreach (var value in values) largest = Math.Max(largest, SizeOf(value));

        return largest;
    }

    /// <summary>end + d * rate, for the distance d.</summary>
    private readonly record struct Line(T End, T Rate)
    {
        public T At(T distance) => End + distance * Rate;

        public static Line operator +(Line a, Line b) => new(a.End + b.End, a.Rate + b.Rate);

        public static Line operator -(Line line) => new(-line.End, -line.Rate);

        public static Line operator -(Line a, Line b) => new(a.End - b.End, a.Rate - b.Rate);

        public static Line operator *(Line line, T factor) => new(line.End * factor, line.Rate * factor);

        public static Line operator /(Line line, T divisor) => new(line.End / divisor, line.Rate / divisor);
    }
}
