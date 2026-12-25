namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// A program whose lowest value is known, and the same one written in other ways. Whole numbers and powers of 2 are
/// all there is, so nothing is rounded on the way, and the value is the same to the last digit.
/// </summary>
/// <param name="Value">The lowest value, from the point that the program was built around.</param>
internal sealed record RewrittenProgram(string Way, QuadraticCase Program, double Value)
{
    private const double Infinity = double.PositiveInfinity;

    /// <summary>Each way to write it again. The numbers of a draw are used as they are needed.</summary>
    public IEnumerable<RewrittenProgram> InOtherWays(Func<int, int, int> whole) =>
    [
        WithAnInputSplit(whole(0, Program.Inputs - 1)),
        WithSumsAsInputs(),
        WithLimitsAsRows(),
        WithSignsTurned(whole),
        WithLimitsThatFollow(whole),
        AsItsDual(),
    ];

    /// <summary>
    /// Chooses a position, what each constraint and limit is worth, and squares, and works out the costs from those:
    /// c = A^T y + s - H x. A price is only given to a limit that is met.
    /// </summary>
    public static RewrittenProgram Choose(Func<int, int, int> whole, int mostInputs)
    {
        var n = whole(1, mostInputs);
        double[] Factors(int most) =>
            [.. Enumerable.Range(0, n).Select(_ => whole(0, 2) == 0 ? 0.0 : whole(-most, most))];

        double[][] squares = [.. Enumerable.Range(0, whole(0, n + 1)).Select(_ => Factors(3))];
        double[][] hessian = [.. Enumerable.Range(0, n).Select(i =>
            Enumerable.Range(0, n).Select(j => squares.Sum(square => square[i] * square[j])).ToArray())];
        double[] x = [.. Enumerable.Range(0, n).Select(_ => (double)whole(-9, 9))];
        double[] costs = [.. hessian.Select(row => -Dot(row, x))];

        (double Lower, double Upper)[] limits = [.. x.Select((at, j) =>
        {
            var slope = whole(0, 4);
            switch (whole(0, 4))
            {
                case 0: return (-Infinity, Infinity);
                case 1: costs[j] += slope; return (at, at + whole(0, 9));
                case 2: costs[j] -= slope; return (-Infinity, at);
                default: return (at - whole(1, 9), at + whole(1, 9));
            }
        })];
        Row[] rows = [.. Enumerable.Range(0, whole(0, n + 2)).Select(_ =>
        {
            var factors = Factors(4);
            var (sum, kind) = (Dot(factors, x), whole(0, 3));
            var price = kind switch { 0 => whole(-5, 5), 1 => whole(0, 4), 2 => -whole(0, 4), _ => 0 };
            for (var j = 0; j < n; j++) costs[j] += price * factors[j];

            return kind switch
            {
                0 => new Row(factors, sum, sum),
                1 => new Row(factors, sum, Infinity),
                2 => new Row(factors, -Infinity, sum),
                _ => new Row(factors, sum - whole(1, 9), sum + whole(1, 9)),
            };
        })];

        var program = new QuadraticCase(
            hessian, costs, rows, [.. limits.Select(limit => limit.Lower)], [.. limits.Select(limit => limit.Upper)]);

        return new("as it was chosen", program, OptimalityJudge.ValueAt(program, x).ToDouble());
    }

    // x = u + v, each with half of the limits. The value stays the same along u - v
    private RewrittenProgram WithAnInputSplit(int split)
    {
        int[] from = [.. Enumerable.Range(0, Program.Inputs), split];
        double[] Take(double[] values) => [.. from.Select(j => values[j])];
        double[] Halve(double[] limits) => [.. from.Select(j => j == split ? limits[j] / 2 : limits[j])];

        return new("with an input split in two", new QuadraticCase(
            [.. from.Select(i => Take(Program.Hessian[i]))],
            Take(Program.Costs),
            [.. Program.Rows.Select(row => row with { Factors = Take(row.Factors) })],
            Halve(Program.Lower),
            Halve(Program.Upper)), Value);
    }

    // a . x between 2 and 5 is a . x - s = 0, with s from 2 to 5
    private RewrittenProgram WithSumsAsInputs()
    {
        var sums = Program.Rows.Length;

        return new("with each sum as an input", new QuadraticCase(
            [.. Program.Hessian.Select(row => Wider(row, sums)), .. NoBend(sums, Program.Inputs + sums)],
            Wider(Program.Costs, sums),
            [.. Program.Rows.Select((row, k) =>
            {
                var factors = Wider(row.Factors, sums);
                factors[Program.Inputs + k] = -1;
                return new Row(factors, 0, 0);
            })],
            [.. Program.Lower, .. Program.Rows.Select(row => row.Lower)],
            [.. Program.Upper, .. Program.Rows.Select(row => row.Upper)]), Value);
    }

    private RewrittenProgram WithLimitsAsRows()
    {
        double[] none = [.. Program.Costs.Select(_ => Infinity)];

        return new("with the limits of the inputs as constraints", Program with
        {
            Rows = [.. Program.Rows, .. Program.Lower.Zip(Program.Upper)
                .Select((limit, j) => new Row(Unit(j, Program.Inputs), limit.First, limit.Second))],
            Lower = [.. none.Select(limit => -limit)],
            Upper = none,
        }, Value);
    }

    // -x in place of x, and a constraint times -2
    private RewrittenProgram WithSignsTurned(Func<int, int, int> whole)
    {
        double[] signs = [.. Program.Costs.Select(_ => whole(0, 1) == 0 ? 1.0 : -1.0)];
        double[] Turn(double[] values, double by = 1) => [.. values.Zip(signs, (value, sign) => value * sign * by + 0)];

        return new("with some signs turned", new QuadraticCase(
            [.. Program.Hessian.Select((row, i) => Turn(row, signs[i]))],
            Turn(Program.Costs),
            [.. Program.Rows.Select(row => new Row(Turn(row.Factors, -2), -2 * row.Upper + 0, -2 * row.Lower + 0))],
            [.. signs.Select((sign, j) => sign > 0 ? Program.Lower[j] : -Program.Upper[j] + 0)],
            [.. signs.Select((sign, j) => sign > 0 ? Program.Upper[j] : -Program.Lower[j] + 0)]), Value);
    }

    // each constraint once more, times 1, 2 or 1/2, and one that adds up the first two
    private RewrittenProgram WithLimitsThatFollow(Func<int, int, int> whole)
    {
        var rows = Program.Rows.ToList();
        foreach (var row in Program.Rows)
        {
            var by = Math.ScaleB(1, whole(-1, 1));
            rows.Add(new([.. row.Factors.Select(factor => factor * by)], row.Lower * by, row.Upper * by));
        }

        if (Program.Rows is [var a, var b, ..])
            rows.Add(new([.. a.Factors.Zip(b.Factors, (p, q) => p + q)], a.Lower + b.Lower, a.Upper + b.Upper));

        return new("with constraints that follow from the others", Program with { Rows = [.. rows] }, Value);
    }

    /// <summary>
    /// The dual of Dorn (1960): the least x^T H x / 2 - b . p with H x + c = A^T p, where p has a price of at least 0
    /// for each lower limit, one of at most 0 for each upper one, and any for an equality. Its value is the first
    /// one's with a minus.
    /// </summary>
    private RewrittenProgram AsItsDual()
    {
        var (n, limits) = (Program.Inputs, new List<(double[] Factors, double Limit, double Lower, double Upper)>());
        foreach (var row in Program.Rows) Add(row);
        for (var j = 0; j < n; j++) Add(new Row(Unit(j, n), Program.Lower[j], Program.Upper[j]));

        void Add(Row row)
        {
            if (row.Lower == row.Upper) limits.Add((row.Factors, row.Lower, -Infinity, Infinity));
            else if (double.IsFinite(row.Lower)) limits.Add((row.Factors, row.Lower, 0, Infinity));
            if (row.Lower != row.Upper && double.IsFinite(row.Upper))
                limits.Add((row.Factors, row.Upper, -Infinity, 0));
        }

        double[] none = [.. Program.Costs.Select(_ => Infinity)];
        return new("as its dual", new QuadraticCase(
            [.. Program.Hessian.Select(row => Wider(row, limits.Count)), .. NoBend(limits.Count, n + limits.Count)],
            [.. new double[n], .. limits.Select(limit => 0 - limit.Limit)],
            [.. Program.Hessian.Select((row, j) => new Row(
                [.. row, .. limits.Select(limit => 0 - limit.Factors[j])],
                0 - Program.Costs[j],
                0 - Program.Costs[j]))],
            [.. none.Select(limit => -limit), .. limits.Select(limit => limit.Lower)],
            [.. none, .. limits.Select(limit => limit.Upper)]), 0 - Value);
    }

    private static double[] Wider(double[] row, int more) => [.. row, .. new double[more]];

    private static double[][] NoBend(int rows, int width) =>
        [.. Enumerable.Range(0, rows).Select(_ => new double[width])];

    private static double[] Unit(int at, int length) =>
        [.. Enumerable.Range(0, length).Select(j => j == at ? 1.0 : 0)];

    private static double Dot(double[] a, double[] b) => a.Zip(b, (p, q) => p * q).Sum();
}
