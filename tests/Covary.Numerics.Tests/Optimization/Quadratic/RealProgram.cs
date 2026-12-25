using QuickCheck;
using QuickCheck.Choices;

namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// Programs as people have them, with numbers of one to six digits as they are typed. Each has an answer, because it
/// is built around a position that keeps every limit, and each square or limit stops the fall.
/// </summary>
internal static class RealProgram
{
    private const double Infinity = double.PositiveInfinity;

    /// <summary>
    /// The least risk for a return, with one to three kinds of cash. Cash often pays just what is asked for, and then
    /// 0.06 * 1e6 and 60000 have another last digit.
    /// </summary>
    public static Generator<QuadraticCase> Portfolio { get; } = Generate.From(source =>
    {
        var n = Whole(source, 2, 6);
        var cash = Whole(source, 1, Math.Min(3, n - 1));
        double[] variances = [.. Enumerable.Range(0, cash).Select(_ =>
            OneIn(source, 4) ? 0 : TimesTenTo(1, -Whole(source, 6, 34)))];
        var paid = Whole(source, -1, 9) / 100.0;
        double[] returns = [.. Enumerable.Range(0, n).Select(i => i < cash ? paid : Whole(source, -2, 12) / 100.0)];
        var miss = source.Draw(Generate.Elements(0, 0, 0.001, 1e-6, 1e-10, 1e-13, 0.03, -0.01));
        var money = source.Draw(Generate.Elements(1, 1000, 1e6, 1e9, 250, 73211.55));

        // no asset pays more than the best, so all in that one is always possible
        var wanted = Math.Min(paid + miss, returns.Max());
        var least = OneIn(source, 4) ? -money / 2 : 0;
        var risk = Covariance(source, n);
        var hasCosts = OneIn(source, 3);
        return new QuadraticCase(
            [.. risk.Select((row, i) => row.Select((bend, j) =>
                i >= cash && j >= cash ? bend : i == j ? variances[i] : 0).ToArray())],
            [.. returns.Select(_ => hasCosts ? Whole(source, -9, 9) / 1000.0 : 0)],
            [new Row([.. returns.Select(_ => 1.0)], money, money), new Row(returns, wanted * money, Infinity)],
            [.. returns.Select(_ => least)],
            [.. returns.Select(_ => OneIn(source, 2) ? money : 2 * money)]);
    });

    /// <summary>
    /// Shares, and cash as the last asset. It pays just what is asked for, but for the rounding of the two numbers, so
    /// all in cash is the least risk.
    /// </summary>
    public static Generator<QuadraticCase> CashThatJustPays { get; } = Generate.From(source =>
    {
        var n = Whole(source, 2, 7);
        var variance = OneIn(source, 4) ? 0 : TimesTenTo(1, -Whole(source, 20, 34));
        var money = Whole(source, 1, 9999) * source.Draw(Generate.Elements(1, 1000, 1e5, 0.01));
        double[] returns = [.. Enumerable.Range(0, n).Select(_ => Whole(source, 1, 120) / 1000.0)];
        var risk = Covariance(source, n);
        for (var i = 0; i < n; i++) risk[i][^1] = risk[^1][i] = 0;
        risk[^1][^1] = variance;
        return new QuadraticCase(
            risk, new double[n],
            [new Row([.. returns.Select(_ => 1.0)], money, money), new Row(returns, returns[^1] * money, Infinity)],
            new double[n], [.. returns.Select(_ => money)]);
    });

    /// <summary>
    /// Flows between places, where what comes in goes out again, to one or two decimals. So one equality follows from
    /// the others, but for its last digit.
    /// </summary>
    public static Generator<QuadraticCase> Flows { get; } = Generate.From(source =>
    {
        var places = Whole(source, 2, 6);
        var decimals = source.Draw(Generate.Elements(10, 100));

        // a ring reaches every place, and some pipes go across
        (int From, int To)[] pipes =
        [
            .. Enumerable.Range(0, places).Select(i => (i, (i + 1) % places)),
            .. Enumerable.Range(0, Whole(source, 0, 3)).Select(_ => (0, Whole(source, 1, places - 1))),
        ];
        int[] given = [.. Enumerable.Range(1, places - 1).Select(_ => Whole(source, -99, 99))];
        given = [-given.Sum(), .. given];

        return new QuadraticCase(
            Diagonal([.. pipes.Select(_ => Whole(source, 0, 20) / 10.0)]),
            [.. pipes.Select(_ => (double)Whole(source, 0, 9))],
            [.. given.Select((amount, place) => new Row(
                [.. pipes.Select(pipe => pipe.From == place ? 1.0 : pipe.To == place ? -1 : 0)],
                amount / (double)decimals, amount / (double)decimals))],
            new double[pipes.Length], [.. pipes.Select(_ => Infinity)]);
    });

    /// <summary>
    /// The mixture that fits readings best, by least squares: |A x - b|^2 for amounts within limits. Two columns are
    /// often the same but for a factor, so many mixtures fit as well.
    /// </summary>
    public static Generator<QuadraticCase> Mixture { get; } = Generate.From(source =>
    {
        var (n, readings) = (Whole(source, 2, 5), Whole(source, 1, 8));
        var decimals = TimesTenTo(1, Whole(source, 0, 4));
        double Typed() => Whole(source, -9999, 9999) / decimals;

        double[][] a =
            [.. Enumerable.Range(0, readings).Select(_ => Enumerable.Range(0, n).Select(_ => Typed()).ToArray())];
        if (OneIn(source, 3)) foreach (var row in a) row[1] = 2 * row[0];
        double[] b = [.. a.Select(_ => Typed())];
        return new QuadraticCase(
            Symmetric(n, (i, j) => 2 * a.Sum(row => row[i] * row[j])),
            [.. Enumerable.Range(0, n).Select(i => -2 * a.Zip(b, (row, y) => row[i] * y).Sum())],
            OneIn(source, 2) ? [new Row([.. Enumerable.Repeat(1.0, n)], 1, 1)] : [],
            new double[n], [.. Enumerable.Repeat(source.Draw(Generate.Elements(1.0, 5)), n)]);
    });

    /// <summary>
    /// The line between two groups of points that keeps furthest from both, as a support vector machine finds it. H has
    /// as many directions as a point has numbers, and is flat in the others.
    /// </summary>
    public static Generator<QuadraticCase> Separation { get; } = Generate.From(source =>
    {
        var (points, numbers) = (2 * Whole(source, 1, 6), Whole(source, 1, 3));
        double[][] x = [.. Enumerable.Range(0, points).Select(_ =>
            Enumerable.Range(0, numbers).Select(_ => Whole(source, -50, 50) / 10.0).ToArray())];
        if (OneIn(source, 3)) x[^1] = x[0]; // the same point in both groups
        double Sign(int i) => i % 2 == 0 ? 1 : -1;

        return new QuadraticCase(
            Symmetric(points, (i, j) => Sign(i) * Sign(j) * x[i].Zip(x[j], (a, b) => a * b).Sum()),
            [.. Enumerable.Repeat(-1.0, points)],
            [new Row([.. Enumerable.Range(0, points).Select(Sign)], 0, 0)],
            new double[points], [.. Enumerable.Repeat(source.Draw(Generate.Elements(1, 0.1, 10, 1000)), points)]);
    });

    /// <summary>
    /// A cart that is brought to 0 with little force, step by step, as in model predictive control. Position and speed
    /// have no limits, and equalities give them from the step before.
    /// </summary>
    public static Generator<QuadraticCase> Control { get; } = Generate.From(source =>
    {
        var steps = Whole(source, 1, 6);
        var time = source.Draw(Generate.Elements(0.1, 0.05, 1));
        var (position, speed) = (Whole(source, -99, 99) / 10.0, Whole(source, -30, 30) / 10.0);
        var effort = source.Draw(Generate.Elements(1, 0.1, 0.01, 1e-4));

        // the inputs of a step are its position, speed and force: p = p0 + time * v0, and v = v0 + time * force
        var n = 3 * steps;
        var rows = new List<Row>();
        for (var i = 0; i < n; i += 3)
        {
            var (moved, sped) = (new double[n], new double[n]);
            (moved[i], sped[i + 1], sped[i + 2]) = (1, 1, -time);
            if (i > 0) (moved[i - 3], moved[i - 2], sped[i - 2]) = (-1, -time, -1);
            var (from, at) = i == 0 ? (position + time * speed, speed) : (0, 0);
            rows.AddRange([new Row(moved, from, from), new Row(sped, at, at)]);
        }

        return new QuadraticCase(
            Diagonal([.. Enumerable.Range(0, n).Select(i => i % 3 == 0 ? 1 : i % 3 == 1 ? 0 : effort)]),
            new double[n], [.. rows],
            [.. Enumerable.Range(0, n).Select(i => i % 3 == 2 ? -5 : -Infinity)],
            [.. Enumerable.Range(0, n).Select(i => i % 3 == 2 ? 5 : Infinity)]);
    });

    /// <summary>Any of these, also with inputs, constraints and costs in other units, such as feet or hours.</summary>
    public static Generator<QuadraticCase> InAnyUnits { get; } =
        from program in Generate.OneOf(Portfolio, Flows, Mixture, Separation, Control)
        from units in Unit.Array(program.Inputs, program.Inputs)
        from rowUnits in Unit.Array(program.Rows.Length, program.Rows.Length)
        from valueUnit in Unit
        select program.InUnits(units, rowUnits, valueUnit);

    private static Generator<double> Unit =>
        Generate.Elements(1, 100, 0.01, 1000, 0.001, 3600, 60, 1e6, 1e-6, 0.3048, 2.54);

    // f_i * f_j / 100 for a market that moves all, and a risk of its own for each
    private static double[][] Covariance(ChoiceSource source, int n)
    {
        double[] market = [.. Enumerable.Range(0, n).Select(_ => Whole(source, -5, 15) / 10.0)];
        double[] own = [.. market.Select(_ => Whole(source, 1, 999) / 10000.0)];
        return Symmetric(n, (i, j) => market[i] * market[j] / 25 + (i == j ? own[i] : 0));
    }

    private static double[][] Symmetric(int n, Func<int, int, double> entry) =>
        [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
            entry(Math.Max(i, j), Math.Min(i, j))).ToArray())];

    private static double[][] Diagonal(double[] bends) => Symmetric(bends.Length, (i, j) => i == j ? bends[i] : 0);

    private static int Whole(ChoiceSource source, int least, int most) => source.Draw(Generate.Between(least, most));

    private static bool OneIn(ChoiceSource source, int count) => Whole(source, 0, count - 1) == count - 1;

    // 6 / 10 is 0.6, but 6 * 0.1 is 0.6000000000000001
    private static double TimesTenTo(int digit, int power) =>
        power < 0 ? digit / Math.Pow(10, -power) : digit * Math.Pow(10, power);
}
