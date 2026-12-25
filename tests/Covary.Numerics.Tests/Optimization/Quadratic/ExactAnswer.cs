using System.Numerics;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

internal enum Verdict
{
    /// <summary>There is a lowest value.</summary>
    Lowest,

    /// <summary>No position keeps every limit.</summary>
    Impossible,

    /// <summary>The value falls without end.</summary>
    Endless,
}

/// <summary>The answer of a small quadratic program, from trying every set of limits in whole numbers.</summary>
/// <remarks>
/// At a lowest point some limits a . x = c are met, and they hold it there: H x + costs = sum(price * a), where each
/// price has the sign of its limit. For the right set of limits these are linear equations. If their solution keeps
/// every limit and has the right signs, it is the lowest, and no other set needs to be tried.
/// <para>
/// Without such a set there is no lowest point. With H = 0 and costs of 0 every position is lowest, so the same search
/// says if there is any position at all.
/// </para>
/// </remarks>
internal sealed record ExactAnswer(Verdict Verdict, double[] Position, double Value, double[] Prices)
{
    /// <summary>Only this position is lowest.</summary>
    public bool HasOnePosition { get; private init; }

    /// <summary>Only these prices explain the derivatives.</summary>
    public bool HasOnePriceEach { get; private init; }

    /// <summary>
    /// A limit is met that holds nothing back. More limits meet there than inputs have to be settled, and then rounding
    /// decides which of them hold.
    /// </summary>
    public bool HasLimitWithoutPrice { get; private init; }

    /// <summary>
    /// The smallest distance of a sum from a limit that it does not meet, or of a price from 0, as a share of its
    /// terms. If it is tiny, rounding of the numbers that go in can change which limits hold.
    /// </summary>
    public double Margin { get; private init; } = 1;

    // one side of a row, or of an input where Row is -1. Side is 1 for a lower limit, and -1 for an upper one
    private sealed record Limit(int Row, int Input, int Side, BigInteger[] Factors, BigInteger Value, bool IsEqual);

    /// <param name="hint">
    /// A position that may be the lowest. The limits that it meets are tried first, which saves time and proves
    /// nothing.
    /// </param>
    public static ExactAnswer Of(QuadraticCase program, double[]? hint = null)
    {
        var search = new Search(program);

        return (hint is null ? null : search.Near(hint)) ?? search.Lowest()
            ?? new(new Search(program with
            {
                Hessian = [.. program.Hessian.Select(row => new double[row.Length])],
                Costs = new double[program.Inputs],
            }).Lowest() is null ? Verdict.Impossible : Verdict.Endless, [], 0, []);
    }

    /// <summary>Whether some position keeps every limit.</summary>
    public static bool IsPossible(QuadraticCase program) => Of(program with
    {
        Hessian = [.. program.Hessian.Select(row => new double[row.Length])],
        Costs = new double[program.Inputs],
    }).Verdict == Verdict.Lowest;

    private sealed class Search
    {
        private readonly QuadraticCase _program;
        private readonly int _inputs;
        private readonly int _power; // every number times 2^_power is whole
        private readonly BigInteger[][] _bends;
        private readonly BigInteger[] _costs;
        private readonly Limit[] _equal; // these always hold
        private readonly Limit[] _others;

        public Search(QuadraticCase program)
        {
            (_program, _inputs) = (program, program.Inputs);
            var numbers = program.Hessian.SelectMany(row => row).Concat(program.Costs)
                .Concat(program.Lower).Concat(program.Upper)
                .Concat(program.Rows.SelectMany(row => (double[])[.. row.Factors, row.Lower, row.Upper]));
            _power = numbers.Where(double.IsFinite).Where(number => number != 0)
                .Select(number => ((Exact)number).Power + (int)BigInteger.TrailingZeroCount(((Exact)number).Whole))
                .Append(0).Min(power => power) * -1 + 1; // and 1 more for the mean of two halves

            _bends = [.. program.Hessian.Select((row, i) =>
                row.Select((bend, j) => (Whole(bend) + Whole(program.Hessian[j][i])) / 2).ToArray())];
            _costs = [.. program.Costs.Select(Whole)];

            var limits = new List<Limit>();
            for (var k = 0; k < program.Rows.Length; k++)
            {
                var row = program.Rows[k];
                Add(k, -1, [.. row.Factors.Select(Whole)], row.Lower, row.Upper);
            }

            for (var i = 0; i < _inputs; i++)
            {
                var one = new BigInteger[_inputs];
                one[i] = Whole(1);
                Add(-1, i, one, program.Lower[i], program.Upper[i]);
            }

            _equal = [.. limits.Where(limit => limit.IsEqual)];
            _others = [.. limits.Where(limit => !limit.IsEqual)];

            void Add(int row, int input, BigInteger[] factors, double lower, double upper)
            {
                if (double.IsFinite(lower)) limits.Add(new(row, input, 1, factors, Whole(lower), lower == upper));
                if (double.IsFinite(upper) && upper != lower)
                    limits.Add(new(row, input, -1, factors, Whole(upper), false));
            }
        }

        private BigInteger Whole(double number)
        {
            Exact exact = number;
            var shift = exact.Power + _power;
            return shift >= 0 ? exact.Whole << shift : exact.Whole >> -shift; // those digits are all 0
        }

        public ExactAnswer? Near(double[] position)
        {
            var largest = position.Select(Math.Abs).Append(0).Max();
            var met = _others.Where(limit =>
            {
                var factors = limit.Row >= 0 ? _program.Rows[limit.Row].Factors
                    : [.. position.Select((_, i) => i == limit.Input ? 1.0 : 0)];
                var (sum, size) = (0.0, 0.0);
                for (var i = 0; i < _inputs; i++)
                {
                    sum += factors[i] * position[i];
                    size += Math.Abs(factors[i]) * (limit.Row >= 0 ? Math.Abs(position[i]) : 0);
                }

                var value = Exact.Divide(limit.Value, 1, -_power);
                return Math.Abs(sum - value) <= 1e-13 * (size + Math.Abs(value));
            }).ToArray();

            return met.Length > 9 ? null : Try(met, _inputs);
        }

        public ExactAnswer? Lowest() => Try(_others, _inputs);

        // every set of up to `most` of these limits, the small ones first
        private ExactAnswer? Try(Limit[] limits, int most)
        {
            for (var size = 0; size <= Math.Min(most, limits.Length); size++)
                if (TryFrom(0, new Limit[size], 0) is { } answer) return answer;

            return null;

            ExactAnswer? TryFrom(int first, Limit[] set, int chosen)
            {
                if (chosen == set.Length) return Solve(set);

                for (var k = first; k <= limits.Length - (set.Length - chosen); k++)
                {
                    // a sum cannot be on both of its limits
                    if (chosen > 0 && set[chosen - 1].Row == limits[k].Row && set[chosen - 1].Input == limits[k].Input)
                        continue;
                    set[chosen] = limits[k];
                    if (TryFrom(k + 1, set, chosen + 1) is { } answer) return answer;
                }

                return null;
            }
        }

        private ExactAnswer? Solve(Limit[] set)
        {
            // [H, -A^T; A, 0] * [x; prices] = [-costs; limits]
            Limit[] held = [.. set, .. _equal];
            var size = _inputs + held.Length;
            var rows = new BigInteger[size][];
            for (var i = 0; i < _inputs; i++)
                rows[i] = [.. _bends[i], .. held.Select(limit => -limit.Factors[i]), -_costs[i]];
            for (var k = 0; k < held.Length; k++)
                rows[_inputs + k] = [.. held[k].Factors, .. new BigInteger[held.Length], held[k].Value];

            if (Eliminate(rows, size) is not { } solution) return null;
            var (unknowns, scale, _) = solution;

            // the unknowns are whole numbers over the same scale
            for (var k = 0; k < set.Length; k++)
                if (unknowns[_inputs + k].Sign * set[k].Side < 0) return null;
            var x = unknowns[.._inputs];
            foreach (var limit in _others)
                if (Beyond(limit, x, scale).Sign > 0) return null;

            return Describe(held, x, unknowns[_inputs..], scale);
        }

        // above 0 if the limit is broken, times 2^(2 * _power) * scale
        private static BigInteger Beyond(Limit limit, BigInteger[] x, BigInteger scale)
        {
            var sum = -limit.Value * scale;
            for (var i = 0; i < x.Length; i++) sum += limit.Factors[i] * x[i];

            return -limit.Side * sum;
        }

        private ExactAnswer Describe(Limit[] held, BigInteger[] x, BigInteger[] multipliers, BigInteger scale)
        {
            var prices = new double[_program.Rows.Length];
            var smallest = double.PositiveInfinity;
            for (var k = 0; k < held.Length; k++)
            {
                if (held[k].Row >= 0) prices[held[k].Row] = Exact.Divide(multipliers[k], scale);
                if (multipliers[k].IsZero || held[k].IsEqual) continue;

                // the price beside the largest derivative that it could explain
                var most = 0.0;
                for (var i = 0; i < _inputs; i++)
                {
                    if (held[k].Factors[i].IsZero) continue;
                    var terms = BigInteger.Abs(_costs[i]) * scale;
                    for (var j = 0; j < _inputs; j++) terms += BigInteger.Abs(_bends[i][j] * x[j]);
                    for (var other = 0; other < held.Length; other++)
                        terms += BigInteger.Abs(held[other].Factors[i] * multipliers[other]);
                    most = Math.Max(most, Exact.Divide(terms, BigInteger.Abs(held[k].Factors[i] * multipliers[k])));
                }

                smallest = Math.Min(smallest, 1 / most);
            }

            var met = held.Where(limit => limit.Row < 0).Select(limit => limit.Input).ToHashSet();
            var metRows = held.Where(limit => limit.Row >= 0).Select(limit => limit.Factors).ToList();
            var hasLimitWithoutPrice = held.Where((limit, k) => !limit.IsEqual && multipliers[k].IsZero).Any();
            foreach (var limit in _others.Except(held))
            {
                var beyond = Beyond(limit, x, scale);
                if (beyond.IsZero)
                {
                    hasLimitWithoutPrice = true;
                    if (limit.Row < 0) met.Add(limit.Input);
                    else metRows.Add(limit.Factors);
                    continue;
                }

                var terms = BigInteger.Abs(limit.Value * scale);
                for (var i = 0; i < _inputs; i++) terms += BigInteger.Abs(limit.Factors[i] * x[i]);
                smallest = Math.Min(smallest, Exact.Divide(-beyond, terms));
            }

            // another lowest point y has H * (y - x) = 0, and stays on each limit that has a price
            BigInteger[][] fix =
            [
                .. _bends.Select(row => row.ToArray()),
                .. held.Where((limit, k) => limit.IsEqual || !multipliers[k].IsZero)
                    .Select(limit => limit.Factors.ToArray()),
            ];

            // the derivatives of inputs between their limits settle the prices, if the rows are linearly independent
            int[] between = [.. Enumerable.Range(0, _inputs).Where(i => !met.Contains(i))];
            BigInteger[][] independent = [.. metRows.Select(row => between.Select(i => row[i]).ToArray())];

            BigInteger value = 0;
            for (var i = 0; i < _inputs; i++)
            {
                value += 2 * _costs[i] * x[i] * scale;
                for (var j = 0; j < _inputs; j++) value += x[i] * _bends[i][j] * x[j];
            }

            return new(Verdict.Lowest, [.. x.Select(unknown => Exact.Divide(unknown, scale))],
                Exact.Divide(value, 2 * scale * scale, -_power), prices)
            {
                HasOnePosition = Eliminate(fix, _inputs, isSolved: false)!.Value.Rank == _inputs,
                HasOnePriceEach = independent.Length == 0 || (between.Length > 0
                    && Eliminate(independent, between.Length, isSolved: false)!.Value.Rank == independent.Length),
                HasLimitWithoutPrice = hasLimitWithoutPrice,
                Margin = smallest,
            };
        }

        /// <summary>
        /// Gauss-Jordan elimination without fractions. A row is multiplied by the pivot where one would divide, and the
        /// pivot before it always divides the result, as Bareiss found, so the numbers stay short.
        /// </summary>
        /// <returns>
        /// The unknowns times a scale above 0. One that nothing settles is 0. Null if the equations disagree.
        /// </returns>
        private static (BigInteger[] Unknowns, BigInteger Scale, int Rank)? Eliminate(
            BigInteger[][] rows, int columns, bool isSolved = true)
        {
            BigInteger last = 1;
            var pivots = new List<int>();
            for (var column = 0; column < columns && pivots.Count < rows.Length; column++)
            {
                var top = pivots.Count;
                var pivot = Array.FindIndex(rows, top, row => !row[column].IsZero);
                if (pivot < 0) continue;

                (rows[top], rows[pivot]) = (rows[pivot], rows[top]);
                var by = rows[top][column];
                for (var i = 0; i < rows.Length; i++)
                {
                    if (i == top) continue;
                    var factor = rows[i][column];
                    for (var j = 0; j < rows[i].Length; j++)
                        rows[i][j] = (by * rows[i][j] - factor * rows[top][j]) / last;
                }

                last = by;
                pivots.Add(column);
            }

            if (!isSolved) return ([], 1, pivots.Count);
            for (var i = pivots.Count; i < rows.Length; i++)
                if (!rows[i][^1].IsZero) return null;

            var unknowns = new BigInteger[columns];
            for (var i = 0; i < pivots.Count; i++) unknowns[pivots[i]] = last.Sign * rows[i][^1];
            return (unknowns, BigInteger.Abs(last), pivots.Count);
        }
    }
}
