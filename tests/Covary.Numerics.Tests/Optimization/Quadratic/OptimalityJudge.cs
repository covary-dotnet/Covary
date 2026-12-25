using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Says whether an answer of QuadraticProgram is the lowest point, for a program of any size. It only needs the program
/// and the numbers that came back, and has no part in how they were found.
/// </summary>
/// <remarks>
/// These are the conditions of Karush, Kuhn and Tucker. The derivatives of the value are H x + c, and the shadow prices
/// y explain a part of them: s = H x + c - A^T y is left. If every limit is kept, a price only belongs to a limit that
/// is met, and s is 0 for an input between its limits, then no small step goes down. The value bends down nowhere, so
/// no large one does.
/// <para>
/// The sums are exact. What is allowed is the rounding of the numbers that go in and come out: (n + 3) * 2^-52 of the
/// terms of a constraint, and as much of the terms of a derivative. 1e-12 of them would be too much, as they can be
/// large and cancel: a cost of 0.002 beside inputs of 2e9 is less than that, and decides a third of the value.
/// </para>
/// </remarks>
internal static class OptimalityJudge
{
    private static readonly double Rounding = Math.ScaleB(1, -52);

    /// <summary>What is wrong with the answer, or null if it is right.</summary>
    /// <param name="right">
    /// A right answer, if one is known. A number that came back counts for at most 100 times what it should be, so that
    /// a wrong one cannot make room for itself. See <see cref="Sizes"/>.
    /// </param>
    /// <param name="bendRoom">
    /// For a hessian that bends down by its own rounding: the share of sqrt(H_ii * H_jj) by which an entry may differ.
    /// </param>
    public static string? FaultOf(
        QuadraticCase program, QuadraticProgram answer, Known? right = null, double bendRoom = 0) => FaultOf(
            program, answer.Position.ToArray(), answer.Value, answer.ShadowPrices.ToArray(), right, bendRoom);

    public static string? FaultOf(
        QuadraticCase program, double[] x, double value, double[] prices, Known? right = null, double bendRoom = 0)
    {
        if (x.Length != program.Inputs) return $"{x.Length} inputs came back";
        if (prices.Length != program.Rows.Length) return $"{prices.Length} shadow prices came back";
        foreach (var number in (double[])[.. x, value, .. prices])
        {
            if (!double.IsFinite(number) || (number == 0 && double.IsNegative(number))) return $"{number} came back";
        }

        var sizes = Sizes.Of(program, x, prices, right);
        return FaultOfInputs(program, x) ?? FaultOfOwnRoom(program, x) ?? FaultOfRows(program, x, prices, sizes)
            ?? FaultOfDerivatives(program, x, prices, sizes, bendRoom)
            ?? FaultOfValue(program, x, value, sizes, bendRoom);
    }

    /// <summary>A position and shadow prices that are right. Others can be as right.</summary>
    public sealed record Known(double[] Position, double[] Prices);

    /// <summary>What the inputs and the prices count for where rounding is measured.</summary>
    /// <remarks>
    /// If prices of 1e20 and -1e20 leave a derivative of -91, they are wrong, but beside 1e20 a -91 is rounding. So a
    /// price counts for at most 100 times the largest that its constraint can need: H x + c and what the right prices
    /// make of it, divided by its factor. An input counts for at most 100 times the largest of its right value, its
    /// limits, and what the constraints would give it.
    /// </remarks>
    public sealed record Sizes(double[] Inputs, double[] Prices)
    {
        public static Sizes Of(QuadraticCase program, double[] x, double[] prices, Known? right)
        {
            var n = x.Length;
            double[] inputs = [.. x.Select(Math.Abs)];
            if (right is not null)
            {
                // without any limit nothing says how large it can be
                var lengths = LengthsAt(program, right.Position);
                for (var i = 0; i < n; i++)
                {
                    var most = Math.Max(lengths[i], Math.Max(IfFinite(program.Lower[i]), IfFinite(program.Upper[i])));
                    if (most > 0) inputs[i] = Math.Min(inputs[i], 100 * most);
                }
            }

            // constraints pass costs on to each other, so one of them alone does not show what its price has to be
            var needed = right?.Prices ?? SmallPrices.At(program, x);
            double[] plain = [.. Enumerable.Range(0, n).Select(i => Math.Abs(program.Costs[i])
                + Enumerable.Range(0, n).Sum(j => Math.Abs(Bend(program, i, j).ToDouble()) * inputs[j]))];
            var passed = SmallPrices.PassedOn(program, plain);
            double[] derivatives = [.. plain.Select((size, i) => size
                + needed.Select((price, k) => Math.Abs(price * program.Rows[k].Factors[i])).Sum())];
            return new(
                inputs, [.. prices.Select((price, k) => Math.Min(
                    Math.Abs(price), Math.Max(100 * MostOf(program.Rows[k]), passed[k])))]);

            double MostOf(Row row) => derivatives
                .Select((derivative, i) => row.Factors[i] == 0 ? 0 : derivative / Math.Abs(row.Factors[i]))
                .Append(0).Max();
        }
    }

    /// <summary>
    /// How large each input can be beside the others: the largest of its value, and of what each constraint and each
    /// derivative would make it from the rest. Where a * x + b * y = c, that is b * y / a, and c / a.
    /// </summary>
    public static double[] LengthsAt(QuadraticCase program, double[] x)
    {
        var n = x.Length;
        double[] sizes = [.. x.Select(Math.Abs)];
        var lengths = sizes.ToArray();
        foreach (var row in program.Rows)
            Widen(row.Factors, Math.Max(IfFinite(row.Lower), IfFinite(row.Upper)));
        for (var i = 0; i < n; i++)
        {
            var bend = Math.Abs(Bend(program, i, i).ToDouble());
            if (bend == 0) continue;
            for (var j = 0; j < n; j++)
                lengths[i] = Math.Max(lengths[i], Math.Abs(Bend(program, i, j).ToDouble()) * sizes[j] / bend);
            lengths[i] = Math.Max(lengths[i], Math.Abs(program.Costs[i]) / bend);
        }

        return lengths;

        void Widen(double[] factors, double limit)
        {
            var largest = limit;
            for (var i = 0; i < n; i++) largest = Math.Max(largest, Math.Abs(factors[i]) * sizes[i]);
            for (var i = 0; i < n; i++)
                if (factors[i] != 0) lengths[i] = Math.Max(lengths[i], largest / Math.Abs(factors[i]));
        }
    }

    private static double IfFinite(double limit) => double.IsFinite(limit) ? Math.Abs(limit) : 0;

    /// <summary>What a constraint may be missed by: a rounding for each product, and a few for its limit.</summary>
    public static double RoomOf(Row row, double[] sizes, double limit)
    {
        var terms = Math.Abs(limit);
        for (var i = 0; i < sizes.Length; i++) terms += Math.Abs(row.Factors[i]) * sizes[i];

        return (sizes.Length + 3) * Rounding * terms;
    }

    /// <summary>
    /// How far a value may be from the lowest one: a few digits of its terms, and what the prices make of the rounding
    /// of the limits. An input that should be 0 can also be 1e-26 of its length, and that costs its derivative.
    /// </summary>
    public static double RoomOfValue(QuadraticCase program, Sizes sizes)
    {
        var n = program.Inputs;
        var lengths = LengthsAt(program, sizes.Inputs);
        var room = 0.0;
        for (var i = 0; i < n; i++)
        {
            var derivative = Math.Abs(program.Costs[i]);
            for (var j = 0; j < n; j++) derivative += Math.Abs(Bend(program, i, j).ToDouble()) * sizes.Inputs[j];
            room += derivative * (1e-14 * sizes.Inputs[i] + 1e-26 * lengths[i]);
            for (var j = 0; j < n; j++)
                room += 1e-52 * lengths[i] * Math.Abs(Bend(program, i, j).ToDouble()) * lengths[j];
        }

        for (var k = 0; k < sizes.Prices.Length; k++)
        {
            var row = program.Rows[k];
            var limit = new[] { row.Lower, row.Upper }.Where(double.IsFinite).Select(Math.Abs).Append(0).Max();
            room += sizes.Prices[k] * RoomOf(row, sizes.Inputs, limit);
        }

        return room;
    }

    /// <summary>x . H . x / 2 + c . x, without rounding.</summary>
    public static Exact ValueAt(QuadraticCase program, double[] x)
    {
        Exact value = 0;
        for (var i = 0; i < x.Length; i++)
        {
            Exact derivative = program.Costs[i];
            for (var j = 0; j < x.Length; j++) derivative += Bend(program, i, j) * x[j] * 0.5;
            value += derivative * x[i];
        }

        return value;
    }

    // each input is within its limits without any room
    private static string? FaultOfInputs(QuadraticCase program, double[] x)
    {
        for (var i = 0; i < x.Length; i++)
        {
            if (x[i] < program.Lower[i] || x[i] > program.Upper[i])
                return $"input {i} is {x[i]:R}, beyond its limits {program.Lower[i]:R} and {program.Upper[i]:R}";
        }

        return null;
    }

    /// <summary>
    /// The last digits of an input allow for more, the larger it is. So where they come near to what the program itself
    /// asks for, nothing is checked any more: beside inputs of 1e29 that cancel, any derivative is rounding.
    /// </summary>
    private static string? FaultOfOwnRoom(QuadraticCase program, double[] x)
    {
        // what the costs and limits make of the inputs, without the position
        var n = x.Length;
        var made = LengthsAt(program, new double[n]);
        for (var i = 0; i < n; i++)
            made[i] = Math.Max(made[i], Math.Max(IfFinite(program.Lower[i]), IfFinite(program.Upper[i])));

        for (var i = 0; i < n; i++)
        {
            var bends = Enumerable.Range(0, n).Select(j => Math.Abs(Bend(program, i, j).ToDouble())).ToArray();
            if (HidesAll(bends, Math.Abs(program.Costs[i])))
                return $"the last digits of the position hide every derivative of input {i}";
        }

        for (var k = 0; k < program.Rows.Length; k++)
        {
            var row = program.Rows[k];
            if (HidesAll([.. row.Factors.Select(Math.Abs)], Math.Max(IfFinite(row.Lower), IfFinite(row.Upper))))
                return $"the last digits of the position hide the limits of constraint {k}";
        }

        return null;

        bool HidesAll(double[] factors, double alone)
        {
            var asked = alone + factors.Zip(made, (factor, length) => factor * length).Sum();
            return asked > 0 && factors.Zip(x, (factor, at) => Rounding * factor * Math.Abs(at)).Sum() > 1e-6 * asked;
        }
    }

    private static string? FaultOfRows(QuadraticCase program, double[] x, double[] prices, Sizes sizes)
    {
        for (var k = 0; k < prices.Length; k++)
        {
            var row = program.Rows[k];
            Exact sum = 0;
            for (var i = 0; i < x.Length; i++) sum += (Exact)row.Factors[i] * x[i];

            // beyond is above 0 where the limit is broken
            foreach (var (limit, side) in new[] { (row.Lower, 1), (row.Upper, -1) })
            {
                var hasPrice = Math.Sign(prices[k]) == side;
                if (double.IsInfinity(limit))
                {
                    if (hasPrice) return $"constraint {k} has a price of {prices[k]:R} for a limit that it has not";
                    continue;
                }

                var beyond = (Exact)side * ((Exact)limit - sum);
                Exact room = RoomOf(row, sizes.Inputs, limit);
                if (beyond > room)
                    return $"constraint {k} breaks its limit of {limit:R} by {beyond.ToDouble():G3}";
                if (hasPrice && -beyond > room)
                    return $"constraint {k} has a price of {prices[k]:R}, and is {-beyond.ToDouble():G3} off its limit";
            }
        }

        return null;
    }

    /// <summary>What adding up a Hessian and costs over data can leave of a 0, as a share of the terms.</summary>
    public static double RoundingOfSums(QuadraticCase program) => 1e-15 * (program.Inputs + 10);

    /// <summary>
    /// What a derivative may be if the value does not bend along the way that input i goes with others, or 0 if it
    /// does. Costs that are sums over data are then only 0 along it as far as those sums are right.
    /// </summary>
    /// <remarks>
    /// With a length in cm and in inches the way is 1 inch more and 2.54 cm less. The others are those between their
    /// limits, or only those of them that are not 0, as an input that nothing moves stays there. The way follows from
    /// H w = 0 and a . w = 0 for each constraint with a price, by elimination.
    /// </remarks>
    private static double RoomAlongALevelWay(QuadraticCase program, double[] x, double[] prices, int i) => Math.Max(
        RoomAlongALevelWay(program, x, prices, i, movesFromZero: false),
        RoomAlongALevelWay(program, x, prices, i, movesFromZero: true));

    private static double RoomAlongALevelWay(
        QuadraticCase program, double[] x, double[] prices, int i, bool movesFromZero)
    {
        var n = program.Inputs;
        double[][] rows =
            [.. program.Hessian, .. program.Rows.Where((_, k) => prices[k] != 0).Select(row => row.Factors)];
        var open = Enumerable.Range(0, n)
            .Where(j => j != i && x[j] > program.Lower[j] && x[j] < program.Upper[j] && (movesFromZero || x[j] != 0))
            .ToList();

        // each input in a unit that makes its largest entry 1, and the same for each row
        double[] units = [.. Enumerable.Range(0, n).Select(j => Largest(rows.Select(row => row[j])))];
        double[][] left = [.. rows.Select(row => row.Select((entry, j) => entry / units[j]).ToArray())
            .Select(row => row.Select(entry => entry / Largest(row)).ToArray())];
        var solved = new List<(int Row, int Input)>();
        while (open.Count > 0)
        {
            var (size, r, j) = (from row in Enumerable.Range(0, left.Length).Except(solved.Select(one => one.Row))
                                from input in open
                                select (Math.Abs(left[row][input]), row, input)).DefaultIfEmpty().Max();
            if (size < 1e-9) break; // these are a mix of the others, and can stay where they are
            foreach (var other in left.Where(row => row != left[r]))
            {
                var share = other[j] / left[r][j];
                for (var k = 0; k < n; k++) other[k] -= share * left[r][k];
            }

            solved.Add((r, j));
            open.Remove(j);
        }

        var way = new double[n];
        way[i] = 1;
        foreach (var (r, j) in solved) way[j] = -left[r][i] / left[r][j] * units[i] / units[j];

        var rounding = RoundingOfSums(program);
        bool IsZero(double[] row, int index)
        {
            Exact sum = 0;
            for (var j = 0; j < n; j++) sum += (Exact)row[j] * way[j];
            // sums are the caller's own numbers, and only have the last digits of their terms
            var share = index < n ? rounding : (n + 2) * Math.ScaleB(1, -52);
            return Exact.Abs(sum) <= share * row.Zip(way, (entry, step) => Math.Abs(entry * step)).Sum();
        }

        return rows.Where((row, index) => !IsZero(row, index)).Any()
            ? 0
            : rounding * program.Costs.Zip(way, (cost, step) => Math.Abs(cost * step)).Sum();

        static double Largest(IEnumerable<double> values)
        {
            var largest = values.Max(Math.Abs);
            return largest == 0 ? 1 : largest;
        }
    }

    private static string? FaultOfDerivatives(
        QuadraticCase program, double[] x, double[] prices, Sizes sizes, double bendRoom)
    {
        var rooms = RoomsOfDerivatives(program, sizes);
        for (var i = 0; i < x.Length; i++)
        {
            var (lower, upper) = (program.Lower[i], program.Upper[i]);
            if (lower == upper) continue;

            Exact derivative = program.Costs[i];
            for (var j = 0; j < x.Length; j++) derivative += Bend(program, i, j) * x[j];
            for (var k = 0; k < prices.Length; k++) derivative -= (Exact)prices[k] * program.Rows[k].Factors[i];

            var room = rooms[i];
            for (var j = 0; j < x.Length; j++)
                room += bendRoom * Math.Sqrt(program.Hessian[i][i] * program.Hessian[j][j]) * sizes.Inputs[j];

            // an input on its lower limit may have a derivative above 0, as it cannot go further down
            var isRight = (x[i] == lower || derivative <= room) && (x[i] == upper || derivative >= -room);
            if (!isRight && Exact.Abs(derivative) > RoomAlongALevelWay(program, x, prices, i))
                return $"input {i} is {x[i]:R}, its derivative is {derivative.ToDouble():G3}, and {room:G3} is allowed";
        }

        return null;
    }

    /// <summary>
    /// The last digits of the terms of each derivative. A price is shared by all inputs of its constraint, and known no
    /// better than the last digit of the largest derivative that it explains, so that is allowed too.
    /// </summary>
    private static double[] RoomsOfDerivatives(QuadraticCase program, Sizes sizes)
    {
        var n = program.Inputs;

        var lengths = LengthsAt(program, sizes.Inputs);
        var (terms, bends) = (program.Costs.Select(Math.Abs).ToArray(), new double[n]);
        for (var i = 0; i < n; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var bend = Math.Abs(Bend(program, i, j).ToDouble());
                terms[i] += bend * sizes.Inputs[j];
                bends[i] += bend * lengths[j];
            }

            for (var k = 0; k < sizes.Prices.Length; k++)
                terms[i] += sizes.Prices[k] * Math.Abs(program.Rows[k].Factors[i]);
        }

        double[] rooms = [.. terms.Select((size, i) => Math.Max((n + 3) * Rounding * size, 1e-28 * bends[i]))];
        foreach (var row in program.Rows)
        {
            var price = 0.0;
            for (var i = 0; i < n; i++)
                if (row.Factors[i] != 0)
                    price = Math.Max(price, (1e-16 * terms[i] + 1e-28 * bends[i]) / Math.Abs(row.Factors[i]));
            for (var i = 0; i < n; i++) rooms[i] = Math.Max(rooms[i], price * Math.Abs(row.Factors[i]));
        }

        return rooms;
    }

    private static string? FaultOfValue(
        QuadraticCase program, double[] x, double value, Sizes sizes, double bendRoom)
    {
        var there = ValueAt(program, x);
        var root = sizes.Inputs.Select((size, i) => Math.Sqrt(Math.Max(0, program.Hessian[i][i])) * size).Sum();

        return Exact.Abs(there - value) > RoomOfValue(program, sizes) + bendRoom * root * root / 2
            ? $"the value is {value:R}, but at the position it is {there.ToDouble():R}" : null;
    }

    // x . H . x is the same for H and for the mean of its two halves
    private static Exact Bend(QuadraticCase program, int i, int j) =>
        ((Exact)program.Hessian[i][j] + program.Hessian[j][i]) * 0.5;
}
