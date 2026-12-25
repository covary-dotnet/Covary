using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>A quadratic program with its lowest point and shadow prices, which are proved in fractions.</summary>
/// <remarks>
/// Prices p of the constraints explain the slopes H * x + c of the inputs, up to a push m that holds an input on its
/// limit: H * x + c = A^T p + m. If each price and push has the sign of the limit that is met there, and H bends down
/// nowhere, then x is the lowest. Fractions have no rounding, so this needs no tolerance.
/// </remarks>
internal sealed record ProvedProgram(
    double[][] Hessian, double[] Costs, LinearConstraint[] Constraints, double[] Lower, double[] Upper,
    Fraction[] Lowest, Fraction[] Prices)
{
    // the error that is allowed in each input and price, as a share of itself
    private const double Within = 1e-9;

    /// <summary>
    /// The error that is allowed besides, as a share of the largest number that an input is worked out from: about ten
    /// times the last digit of a double. So 6e-8 beside 1e7 may be off by 2e-8, but not by as much again.
    /// </summary>
    public double Digits { get; init; } = 2e-15;

    /// <summary>
    /// The same for two constraints that are nearly equal, as a share of the largest input: the last digits of their
    /// limits, divided by what the two are apart.
    /// </summary>
    public double PairDigits { get; init; }

    private int Inputs => Costs.Length;

    /// <summary>
    /// Works the lowest point out from the limits that hold it, which are those that <paramref name="near"/> meets, or
    /// some of them. Null if none of these is proved.
    /// </summary>
    public static ProvedProgram? From(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper,
        double[] near)
    {
        var n = costs.Length;
        double?[] fixedAt = [.. near.Select((x, i) =>
            IsNear(x, lower[i]) ? lower[i] : IsNear(x, upper[i]) ? upper[i] : (double?)null)];
        var met = constraints.Select((constraint, k) =>
        {
            var sum = near.Select((x, i) => constraint.Factors[i] * x).Sum();
            return (Row: k, Limit: IsNear(sum, constraint.Lower) ? constraint.Lower : constraint.Upper,
                IsMet: IsNear(sum, constraint.Lower) || IsNear(sum, constraint.Upper));
        }).Where(row => row.IsMet).ToArray();

        // all of them first, and then without some of them, as one that is met need not hold it
        for (var without = 0; without < 1 << (met.Length + n); without++)
        {
            var rows = met.Where((_, k) => (without >> k & 1) == 0).ToArray();
            double?[] held = [.. fixedAt.Select((limit, i) => (without >> (met.Length + i) & 1) == 0 ? limit : null)];
            if (Solve(rows, held) is { } program && program.IsProved()) return program;
        }

        return null;

        bool IsNear(double x, double limit) => double.IsFinite(limit)
            && Math.Abs(x - limit) <= 1e-14 * Math.Max(Math.Abs(limit), near.Max(Math.Abs));

        // the slopes of the free inputs are 0, less what the constraints pay: H x + c - A^T p = 0, and A x = limit
        ProvedProgram? Solve((int Row, double Limit, bool)[] rows, double?[] held)
        {
            int[] free = [.. Enumerable.Range(0, n).Where(i => held[i] is null)];
            Fraction Held(int i) => (Fraction)(held[i] ?? 0);
            Fraction Mean(int i, int j) => ((Fraction)hessian[i][j] + (Fraction)hessian[j][i]) / 2;

            List<Fraction[]> equations = [];
            foreach (var i in free)
            {
                var right = -(Fraction)costs[i];
                for (var j = 0; j < n; j++) right -= Mean(i, j) * Held(j);
                equations.Add(
                    [.. free.Select(j => Mean(i, j)), .. rows.Select(row => -At(row.Row, i)), right]);
            }

            foreach (var (row, limit, _) in rows)
            {
                var right = (Fraction)limit;
                for (var j = 0; j < n; j++) right -= At(row, j) * Held(j);
                equations.Add([.. free.Select(j => At(row, j)), .. rows.Select(_ => (Fraction)0), right]);
            }

            Fraction[][] solved = [.. equations];
            if (Eliminate(solved, solved.Length) < solved.Length) return null;

            Fraction[] solution = [.. solved.Select((row, i) => row[^1] / row[i])];
            var prices = new Fraction[constraints.Length];
            for (var k = 0; k < rows.Length; k++) prices[rows[k].Row] = solution[free.Length + k];
            return new ProvedProgram(
                hessian, costs, constraints, lower, upper,
                [.. Enumerable.Range(0, n).Select(i => held[i] is null ? solution[Array.IndexOf(free, i)] : Held(i))],
                prices);
        }

        Fraction At(int row, int i) => (Fraction)constraints[row].Factors[i];
    }

    /// <summary>The position, the value and the prices. Where more than one is right, any of them will do.</summary>
    public IEnumerable<Question> Questions()
    {
        var hessian = Matrix<double>.From(Hessian);
        var program = new { hessian, costs = Costs, rows = Constraints, lower = Lower, upper = Upper };
        double[] lowest = [.. Lowest.Select(x => x.ToDouble())];

        double[][] mean = [.. Hessian.Select((row, i) => row.Select((_, j) => Bend(i, j).ToDouble()).ToArray())];
        var known = new KnownProgram(mean, Costs, Constraints, Lower, Upper, lowest);
        yield return Ask(
            program, q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Position,
            known: lowest, Within,
            isRight: HasOnePosition() ? found => AreClose(found, lowest, PositionRooms()) : known.IsLowest);

        var (value, room) = ValueAndRoom();
        yield return Ask(
            program, q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Value,
            known: value, Within, isRight: found => AreClose(found, [value], [room]));

        if (Constraints.Length > 0)
        {
            yield return Ask(
                program, q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).ShadowPrices,
                known: Prices.Select(price => price.ToDouble()).ToArray(), Within, isRight: ExplainTheSlopes);
        }
    }

    /// <summary>True if the prices and the limits prove that nothing is lower than Lowest.</summary>
    public bool IsProved()
    {
        for (var k = 0; k < Constraints.Length; k++)
        {
            var (sum, price) = (SumOf(k), Prices[k]);
            var (lower, upper) = (Constraints[k].Lower, Constraints[k].Upper);
            if (IsBelow(sum, lower) || IsAbove(sum, upper)) return false;
            if ((price > 0 && !IsOn(sum, lower)) || (price < 0 && !IsOn(sum, upper))) return false;
        }

        for (var i = 0; i < Inputs; i++)
        {
            var (x, push) = (Lowest[i], Push(i));
            if (IsBelow(x, Lower[i]) || IsAbove(x, Upper[i])) return false;
            if ((push > 0 && !IsOn(x, Lower[i])) || (push < 0 && !IsOn(x, Upper[i]))) return false;
        }

        return true;
    }

    // another lowest point y has H * (y - x) = 0, and stays on each limit with a price or a push. So x is the only one
    // if nothing but 0 does that
    private bool HasOnePosition()
    {
        int[] free = [.. Enumerable.Range(0, Inputs).Where(i => Push(i) == 0 && Lower[i] != Upper[i])];
        var rows = Enumerable.Range(0, Inputs).Select(i => free.Select(j => Bend(i, j)).ToArray()).Concat(
            Enumerable.Range(0, Constraints.Length)
                .Where(k => Prices[k] != 0 || Constraints[k].Lower == Constraints[k].Upper)
                .Select(k => free.Select(j => (Fraction)Constraints[k].Factors[j]).ToArray()));

        return Eliminate([.. rows], free.Length) == free.Length;
    }

    private double[] PositionRooms()
    {
        var pair = PairDigits * Lowest.Max(x => Math.Abs(x.ToDouble()));
        return [.. Lengths().Select(length => pair + Digits * length)];
    }

    // a * x + b * y = c gives x from b * y / a, in the unit of x. So does a slope of 0
    private double[] Lengths()
    {
        var rows = Constraints.Select(constraint => constraint.Factors.ToArray()).ToArray();
        return [.. Enumerable.Range(0, Inputs).Select(i => rows.Append(Hessian[i])
            .Where(row => row[i] != 0)
            .SelectMany(row => row.Select((factor, j) => Math.Abs(factor * Lowest[j].ToDouble() / row[i])))
            .Append(Math.Abs(Lowest[i].ToDouble())).Max())];
    }

    /// <summary>
    /// True if the prices explain the slopes at the lowest point, as in IsProved, but for rounding. Often other prices
    /// than the known ones do that too: where many limits meet, or where two that differ by 1e-8 both hold it. The last
    /// digit of such a limit moves an input by 1e-8, its slope by as much, and so the prices by about 1.
    /// </summary>
    private bool ExplainTheSlopes(double[] prices)
    {
        if (prices.Length != Constraints.Length || !prices.All(double.IsFinite)) return false;

        var rooms = PositionRooms();
        for (var k = 0; k < prices.Length; k++)
        {
            var (factors, price) = (Constraints[k].Factors.ToArray(), prices[k]);
            var limit = price > 0 ? Constraints[k].Lower : Constraints[k].Upper;
            var room = factors.Zip(rooms, (factor, by) => Math.Abs(factor) * by).Sum();
            if (price != 0 && !IsNear(SumOf(k), limit, room)) return false;
        }

        // how far the last digits of the inputs move the slopes. Prices of that size can be right beside a tiny slope
        double[] moved = [.. Hessian.Select(row => row.Zip(rooms, (bend, by) => Math.Abs(bend * by)).Sum())];
        var explained = this with { Prices = [.. prices.Select(price => (Fraction)price)] };
        for (var i = 0; i < Inputs; i++)
        {
            // other prices far above these do not get more room for being so large
            var (terms, found) = (Math.Abs(Costs[i]), 0.0);
            for (var j = 0; j < Inputs; j++) terms += Math.Abs(Hessian[i][j] * Lowest[j].ToDouble());
            for (var k = 0; k < prices.Length; k++)
            {
                terms += Math.Abs(Prices[k].ToDouble() * Constraints[k].Factors[i]);
                found += Math.Abs(prices[k] * Constraints[k].Factors[i]);
            }

            var room = 1e-12 * (terms + Math.Min(found, 100 * terms + moved.Max())) + moved[i];

            var push = explained.Push(i).ToDouble();
            if (push > room && !IsNear(Lowest[i], Lower[i], rooms[i])) return false;
            if (push < -room && !IsNear(Lowest[i], Upper[i], rooms[i])) return false;
        }

        return true;
    }

    private static bool AreClose(double[] found, double[] expected, double[] rooms) =>
        found.Length == expected.Length && Enumerable.Range(0, found.Length).All(i =>
            Math.Abs(found[i] - expected[i]) <= Within * Math.Abs(expected[i]) + rooms[i]);

    // a limit is known to its last digits, and its price says what those are worth
    private (double Value, double Room) ValueAndRoom()
    {
        var (value, size) = ((Fraction)0, 0.0);
        for (var i = 0; i < Inputs; i++)
        {
            Add((Fraction)Costs[i] * Lowest[i]);
            for (var j = 0; j < Inputs; j++) Add(Lowest[i] * Bend(i, j) * Lowest[j] / 2);
        }

        var room = 1e-14 * size;
        for (var k = 0; k < Constraints.Length; k++)
        {
            var terms = Lowest.Select((x, i) => Math.Abs(Constraints[k].Factors[i] * x.ToDouble())).Sum();
            room += 1e-15 * Math.Abs(Prices[k].ToDouble()) * terms;
        }

        // where the lowest value is 0, the last digits of the inputs still add their squares
        double[] digits = [.. Lengths().Select(length => Digits * length)];
        for (var i = 0; i < Inputs; i++)
            for (var j = 0; j < Inputs; j++) room += Math.Abs(Hessian[i][j]) * digits[i] * digits[j];

        return (value.ToDouble(), room);

        void Add(Fraction term) => (value, size) = (value + term, size + Math.Abs(term.ToDouble()));
    }

    private Fraction Push(int i)
    {
        var slope = (Fraction)Costs[i];
        for (var j = 0; j < Inputs; j++) slope += Bend(i, j) * Lowest[j];
        for (var k = 0; k < Constraints.Length; k++) slope -= Prices[k] * (Fraction)Constraints[k].Factors[i];

        return slope;
    }

    // x . H . x only sees the mean of the two halves
    private Fraction Bend(int i, int j) => ((Fraction)Hessian[i][j] + (Fraction)Hessian[j][i]) / 2;

    private Fraction SumOf(int k)
    {
        Fraction sum = 0;
        for (var i = 0; i < Inputs; i++) sum += (Fraction)Constraints[k].Factors[i] * Lowest[i];

        return sum;
    }

    private static bool IsBelow(Fraction x, double limit) => double.IsFinite(limit) && x < (Fraction)limit;

    private static bool IsAbove(Fraction x, double limit) => double.IsFinite(limit) && x > (Fraction)limit;

    private static bool IsNear(Fraction x, double limit, double room) =>
        double.IsFinite(limit) && Math.Abs((x - (Fraction)limit).ToDouble()) <= room;

    private static bool IsOn(Fraction x, double limit) => double.IsFinite(limit) && x == (Fraction)limit;

    // Gauss-Jordan elimination on the first columns. Gives how many of the rows are independent there
    private static int Eliminate(Fraction[][] rows, int columns)
    {
        var rank = 0;
        for (var column = 0; column < columns && rank < rows.Length; column++)
        {
            var pivot = Array.FindIndex(rows, rank, row => row[column] != 0);
            if (pivot < 0) continue;

            (rows[rank], rows[pivot]) = (rows[pivot], rows[rank]);
            for (var i = 0; i < rows.Length; i++)
            {
                if (i == rank || rows[i][column] == 0) continue;
                var factor = rows[i][column] / rows[rank][column];
                for (var j = column; j < rows[i].Length; j++) rows[i][j] -= factor * rows[rank][j];
            }

            rank++;
        }

        return rank;
    }
}
