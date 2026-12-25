using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

internal sealed class QuadraticPrograms : IArea
{
    public string Name => "Quadratic programs";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        foreach (var kind in new[] { "plain", "small", "flat", "zero", "cancel" })
        {
            for (var i = 0; i < 300; i++)
            {
                yield return Lowest(KnownProgram.Draw(random, kind));
            }
        }

        // p(x - a)^2 + r(y - b)^2 is lowest at (a, b), and the constraint goes through that point
        for (var i = 0; i < 1500; i++)
        {
            var (p, r) = (random.Next(1, 10) / 5.0, random.Next(1, 10) / 5.0);
            var (a, b, f, g) = (random.Next(-3, 4), random.Next(-3, 4), random.Next(-3, 4), random.Next(1, 4));
            yield return Ask(
                new
                {
                    hessian = Matrix<double>.From([[p, 0], [0, r]]),
                    costs = new[] { -p * a, -r * b },
                    rows = new[] { LinearConstraint.AtLeast([f, g], f * a + g * b) },
                },
                q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, lower: []).Position,
                known: new double[] { a, b });
        }

        // (x - y)^2 / 2 - gain * x, where large + x - y = large. So x = y, and only their limit stops them
        var grid =
            from large in new[] { 1, 1e3, 1e5, 1e7, 1e9, 1e10 }
            from gain in new[] { 1e-2, 1e-4, 1e-6, 1e-8, 1e-10 }
            from limit in new[] { 1, 10, 1e3, 1e6 }
            select (large, gain, limit);
        foreach (var (large, gain, limit) in grid)
        {
            yield return Ask(
                new
                {
                    hessian = Matrix<double>.From([[0, 0, 0], [0, 1, -1], [0, -1, 1]]),
                    costs = new[] { 0, -gain, 0 },
                    rows = new[] { LinearConstraint.Exactly([1, 1, -1], large) },
                    lower = new[] { large, 0, 0 },
                    upper = new[] { large, limit, limit },
                },
                q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Position,
                known: new[] { large, limit, limit }, within: 1e-6);
        }

        foreach (var question in Portfolios(random)) yield return question;
        foreach (var question in LargeAmounts(random)) yield return question;
        foreach (var question in KnownFaults()) yield return question;

        // met: many limits in one point. Repeated: constraints given again. Nearly equal: two that agree to 6 to 11
        // digits. Huge prices: up to 1e11, which cancel between two of those. Large constant: up to 3e10 in the inputs.
        // Cancel: large inputs that cancel in H x, beside tiny costs. Halves: those of the hessian differ. Units: from
        // 1e-7 to 1e7
        foreach (var family in new[]
            { "met", "repeated", "nearly equal", "huge prices", "large constant", "cancel", "halves", "units" })
        {
            for (var i = 0; i < 100; i++)
            {
                foreach (var question in Chosen(random, family).Questions()) yield return question;
            }
        }

        foreach (var question in Cash(random)) yield return question;
        for (var i = 0; i < 150; i++) yield return WithoutEnd(random);
        for (var i = 0; i < 150; i++) yield return Conflict(random);
    }

    private static Question Lowest(KnownProgram p, Func<double[], bool>? isRight = null) => Ask(
        new { hessian = p.HessianMatrix, costs = p.Costs, rows = p.Constraints, lower = p.Lower, upper = p.Upper },
        q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Position,
        known: p.Lowest.Length == 0 ? NoAnswer : p.Lowest, isRight: isRight ?? p.IsLowest);

    /// <summary>The least risk for a return, with a deposit that has almost no risk.</summary>
    private static IEnumerable<Question> Portfolios(Random random)
    {
        for (var i = 0; i < 600; i++)
        {
            var n = random.Next(3, 6);
            var variance = new[] { 0, 1e-34, 1e-26, 1e-20, 1e-12 }[random.Next(5)];
            double[] returns = [.. Enumerable.Range(0, n).Select(_ => random.Next(-2, 13) / 100.0)];
            var money = new[] { 1, 1, 1000, 1e6 }[random.Next(4)];
            var target = random.Next(2) == 0 ? returns[^1] : Math.Min(returns.Max(), random.Next(0, 9) / 100.0);
            LinearConstraint[] rows =
            [
                LinearConstraint.Exactly([.. returns.Select(_ => 1.0)], money),
                LinearConstraint.AtLeast(returns, target * money),
            ];

            // the last one is the deposit. If it pays enough, all goes there, but for the odd part in 100 million
            var p = Solve(Covariance(random, n, variance), new double[n], rows, [.. returns.Select(_ => money)]);
            yield return target > returns[^1] ? Lowest(p)
                : Lowest(p, found => found[..^1].All(share => Math.Abs(share) <= 1e-6 * money));
        }
    }

    // no lowest point if nothing meets the constraints
    private static KnownProgram Solve(double[][] hessian, double[] costs, LinearConstraint[] rows, double[] upper)
    {
        var lower = new double[costs.Length];
        return KnownProgram.Solve(hessian, costs, rows, lower, upper)
            ?? new KnownProgram(hessian, costs, rows, lower, upper, Lowest: []);
    }

    // G G^T + I / 8 for the risky ones, which has no flat direction
    private static double[][] Covariance(Random random, int n, double variance)
    {
        double[][] g = [.. Enumerable.Range(0, n - 1).Select(_ =>
            Enumerable.Range(0, n).Select(_ => (double)random.Next(-4, 5)).ToArray())];
        return [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
            i == n - 1 || j == n - 1 ? (i == j ? variance : 0)
            : (g[i].Zip(g[j], (a, b) => a * b).Sum() + (i == j ? 0.125 : 0)) / 1024).ToArray())];
    }

    /// <summary>One amount up to 1e10 beside small ones, and values that are flat in some direction.</summary>
    private static IEnumerable<Question> LargeAmounts(Random random)
    {
        for (var i = 0; i < 3000; i++)
        {
            var n = random.Next(3, 6);
            var large = Math.Pow(10, random.Next(3, 11));
            var small = Math.Pow(10, -random.Next(0, 9));
            var columns = random.Next(1, n);
            int[][] g = [.. Enumerable.Range(0, n).Select(row =>
                Enumerable.Range(0, columns).Select(_ => row == 0 ? 0 : random.Next(-2, 3)).ToArray())];
            LinearConstraint[] rows = [.. Enumerable.Range(0, random.Next(1, 3)).Select(_ =>
            {
                double[] factors = [1, .. Enumerable.Range(1, n - 1).Select(_ => (double)random.Next(-2, 3))];
                var off = random.Next(0, 4);
                return random.Next(3) switch
                {
                    0 => LinearConstraint.Exactly(factors, large + off),
                    1 => LinearConstraint.AtMost(factors, large + off),
                    _ => LinearConstraint.AtLeast(factors, large - off),
                };
            })];
            yield return Lowest(Solve(
                [.. g.Select(row => g.Select(other => (double)row.Zip(other, (a, b) => a * b).Sum()).ToArray())],
                [random.Next(-2, 3) / large, .. Enumerable.Range(1, n - 1).Select(_ => random.Next(-9, 10) * small)],
                rows,
                [large, .. Enumerable.Range(1, n - 1).Select(_ => new[] { 10, 1000, large }[random.Next(3)])]));
        }
    }

    /// <summary>Programs that were refused, or had a wrong answer, in some version.</summary>
    private static IEnumerable<Question> KnownFaults()
    {
        const double none = double.PositiveInfinity;

        // 0.2 * 3 is 0.6000000000000001, so the lowest point is only 4e-16 off the constraint
        const double cost = -0.2 * 3;
        ProvedProgram[] programs =
        [
            new([[0.2, 0], [0, 0.2]], [0, cost], [LinearConstraint.AtLeast([2, 1], 3)], [-none, -none], [none, none],
                [0, -(Fraction)cost / (Fraction)0.2], [0]),

            // two constraints that differ by 2e-11, and neither matters
            new([[3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 6, 0], [0, 0, 0, 1]], [-5, -8, -9, 3],
                [
                    LinearConstraint.AtMost([-0.7, 0.3, 0.9, -0.3], 1),
                    LinearConstraint.AtMost([-0.7, 0.30000000002, 0.9, -0.3], 1),
                    LinearConstraint.AtMost([8e-8, -0.5, 0.6, 0.7], 1),
                    LinearConstraint.AtMost([-0.3, 0.6, -0.2, -0.7], 1)
                ],
                new double[4], [9, 9, 9, 9], [new(5, 3), new(8, 3), new(3, 2), 0], new Fraction[4]),

            // a tiny cost beside inputs of 2e8. The curved part is (2x + y - z)^2 / 2
            new([[4, 2, -2], [2, 1, -1], [-2, -1, 1]], [0, 0, -0.002], [LinearConstraint.AtMost([1, 0, 1], 2e8)],
                new double[3], [none, 2e8, none], [0, 200000000, 200000000], [(Fraction)(-0.002)]),

            // a small input is what is left between two large numbers. More than one position is lowest
            new([[0, 0, 0], [0, 1, 1], [0, 1, 1]], [0, -6e-8, 6e-8],
                [LinearConstraint.AtLeast([1, 2, 1], 9999998), LinearConstraint.AtMost([1, 1, 2], 10000000)],
                new double[3], [10000000, 1000, 1000], [9999999, (Fraction)6e-8, 0], [0, 0]),

            // the two halves differ by 4e-6
            From([[1, 0.999999], [0.999995, 1]], [-1, -2], [], [-none, -none], [none, none], [-166666, 166667]),

            // units that are 1e10 apart
            From(
                [
                    [2.3283064365386963e-10, 0, 0, 0], [0, 1.52587890625e-05, 0, 0],
                    [0, 0, 1.5916157281026244e-12, 0], [0, 0, 0, 3.197442310920451e-14]
                ],
                [2.384185791015625e-07, -0.000274658203125, -7.450580596923828e-09, -4.190951585769653e-09],
                [
                    LinearConstraint.AtLeast(
                        [-2.384185791015625e-08, 1.8310546875e-05, 1.1175870895385742e-09, 0], 0.00015869140624999998),
                    LinearConstraint.AtLeast([-0.2, 153.6, 0.009375, 3.125e-14], 1331.2000000040957)
                ],
                new double[4], [4608, 18, 147456, 1179648], [0, 18, 4681.142857142857, 131072]),

            // more that is left between large numbers
            From([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, -1], [0, 0, -1, 1]], [-2e-9, -4e-6, 7e-6, -7e-6],
                [
                    LinearConstraint.Exactly([1, 2, 1, 2], 1000000003),
                    LinearConstraint.AtMost([1, -2, -2, -1], 1000000003)
                ],
                new double[4], [1e9, 1000, 10, 10], [999998002.999986, 1000, 0, 6.996e-6]),
            From(
                [[0, 0, 0, 0, 0], [0, 2, 3, 0, -3], [0, 3, 5, 0, -4], [0, 0, 0, 0, 0], [0, -3, -4, 0, 5]],
                [1e-6, -8e-8, 3.0000000000000004e-8, -8e-8, -6.000000000000001e-8],
                [
                    LinearConstraint.AtLeast([1, 0, 0, -1, -1], 999997),
                    LinearConstraint.AtLeast([1, -1, 2, 1, 1], 999997)
                ],
                new double[5], [1e6, 10, 1e6, 1000, 1000], [999997, 1.04e-8, 5.2e-9, 0, 0]),
            From([[0, 0, 0], [0, 5, 2], [0, 2, 1]], [2e-9, 1e-6, -4.9999999999999996e-6],
                [LinearConstraint.AtLeast([1, -1, -2], 999999999)],
                new double[3], [1e9, 1000, 1e9], [999999999.00001, 0, 4.996e-6]),

            // nearly the same constraints, where one was off, or the prices were not known
            From([[25, -11, 14, 8], [-11, 25, -7, 13], [14, -7, 21, -1], [8, 13, -1, 24.5]],
                [-121.5, -63.5, -75, -129.75],
                [
                    LinearConstraint.AtMost([6.821210263296962e-13, -0.5, 0.5, -0.375], -2.1562499999954525),
                    LinearConstraint.Exactly([0, 0.5, -0.5, 0.375], 2.15625)
                ],
                new double[4], [6, 5, 7, 7], [6, 5, 1.25, 0.75]),
            From([[16.5, 5, -5, -3], [5, 29.5, -18, 15], [-5, -18, 27, -1], [-3, 15, -1, 16.5]],
                [-95.24999856948853, -56.437499046325684, -1.75, -27.25],
                [
                    LinearConstraint.Exactly([1, 0.375, -1, 0.5], 5.0625),
                    LinearConstraint.AtMost([3, 1.125, -3, 1.5000000000002274], 15.187500000000341),
                    LinearConstraint.Exactly([0.9999971389770508, 0.3749980926513672, -1, 0.5], 5.0624799728393555)
                ],
                [0, -3, 0, 0], [6, 2, 7, 8], [6, 1.5, 2.25, 1.5]),
            From(
                [
                    [19.5, 9, 9, 8, 18], [9, 19.5, -4, 14, 3], [9, -4, 23, -3, 10], [8, 14, -3, 23.5, -1],
                    [18, 3, 10, -1, 26]
                ],
                [-121.6875, -74.50000000000728, -121.56250000000364, -52.0625, -97.375],
                [
                    LinearConstraint.AtMost([-0.625, 0.750000000007276, 0.875000000003638, 0.375, -0.25],
                        5.781250000045475),
                    LinearConstraint.AtMost([-1.875, 2.2499999403953552, 2.625, 1.125, -0.75], 17.343749806284904),
                    LinearConstraint.Between([-0.625, 0.75, 0.875, 0.375, -0.25], 4.78125, 5.78125)
                ],
                new double[5], [7, 5, 5, 7, 5], [2.25, 3.75, 5, 0, 0]) with { PairDigits = 1e-6 },

            new([[15, 6, -1], [6, 20, -3], [-1, -3, 2.5]], [-43.25, -164.8125, 10.500000000043656],
                [
                    LinearConstraint.Between([-0.5, -0.625, 0], -8.625, -5.625),
                    LinearConstraint.Between([0.625, -1, 0.375], -8.125, -6.875),
                    LinearConstraint.AtMost([0.625, -1, 0.3750000074505806], -7.124999962747097),
                    LinearConstraint.AtMost([-0.5, -0.625, -2.9103830456733704e-11], -5.625000000145519),
                    LinearConstraint.AtMost(
                        [-0.6250000009313226, 1.0000000004656613, -0.37499999860301614], 7.125000011641532)
                ],
                new double[3], [6, 9, 5], [0, 9, 5], [-2, 0, 0, new(-3, 2), 0]),
            new([[23.5, 4, 16, -5], [4, 6.5, 0, -3], [16, 0, 17.5, -2], [-5, -3, -2, 8]],
                [-27.375, 8.25, -26.000000000021828, -30.75],
                [
                    LinearConstraint.AtMost([0.75, 0.75, -0.6249999850988388, -0.625], -1.4374999552965164),
                    LinearConstraint.Exactly([1, -1.5, 0, -1.9999923706054688], -7.749961853027344),
                    LinearConstraint.Exactly([-0.75, -0.7500019073486328, 0.625, 0.625], 1.4375),
                    LinearConstraint.Exactly([0.5, -0.75, -2.1827872842550278e-11, -1], -3.875),
                    LinearConstraint.Exactly([0.5, -0.75, 0, -1], -3.875),
                    LinearConstraint.Exactly([-0.75, -0.75, 0.625, 0.625], 1.4375)
                ],
                new double[4], [9, 8, 9, 5], [new(9, 4), 0, 0, 5], [0, 0, 0, 1, 0, 0])
        ];

        return programs.SelectMany(program => program.IsProved() ? program.Questions()
            : throw new InvalidOperationException($"This is not the lowest point: {program}"));

        static ProvedProgram From(
            double[][] hessian, double[] costs, LinearConstraint[] rows, double[] lower, double[] upper,
            double[] near) =>
            ProvedProgram.From(hessian, costs, rows, lower, upper, near)
                ?? throw new InvalidOperationException($"[{string.Join(", ", near)}] is not near the lowest point");
    }

    /// <summary>
    /// Chooses the lowest point, the limits that hold it and their prices, and then the costs that fit. All numbers are
    /// whole ones times a power of 2, and those that a double had to round are drawn again.
    /// </summary>
    private static ProvedProgram Chosen(Random random, string family)
    {
        while (true)
        {
            var program = DrawChosen(random, family);
            if (program.IsProved()) return program;
        }
    }

    private static ProvedProgram DrawChosen(Random random, string family)
    {
        double Power(int least, int most) => Math.ScaleB(1, random.Next(least, most + 1));
        int[] Whole(int count, int most) => [.. Enumerable.Range(0, count).Select(_ => random.Next(-most, most + 1))];

        var n = random.Next(2, 6);
        var size = family == "cancel" ? Power(4, 30) : 1;
        double[] x = [.. Enumerable.Range(0, n).Select(_ => random.Next(3) == 0 ? 0 : size * random.Next(1, 16) / 4)];

        // H = G^T G. To cancel, each row of G is at right angles to x, so that H * x is 0 in spite of its large terms
        var curves = family == "cancel" ? random.Next(1, n) : random.Next(1, n + 3);
        double[][] g = [.. Enumerable.Range(0, curves).Select(_ =>
        {
            if (family != "cancel") return [.. Whole(n, 3)];
            var row = new double[n];
            var (i, j) = (random.Next(n), random.Next(n));
            if (i != j) (row[i], row[j]) = (x[j] / size, -x[i] / size);
            return row;
        })];
        double[][] hessian = [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
            g.Sum(row => row[i] * row[j])).ToArray())];

        // what holds the inputs. Tiny costs beside large terms, and huge prices, show what is taken for rounding
        var tiny = family == "cancel" ? Power(-30, 0) : 1;
        var lower = new double[n];
        double[] upper = [.. x.Select(value => value > 0 && random.Next(3) == 0 ? value : 16 * size)];
        double[] costs = [.. x.Select((value, i) =>
            tiny * random.Next(0, 4) * (value == 0 ? 1 : value == upper[i] ? -1 : 0))];
        var closest = 1.0;
        var rows = new List<(double[] Factors, double Lower, double Upper, double Price)>();
        for (var k = family == "met" ? random.Next(n, 2 * n + 1) : random.Next(1, 4); k > 0; k--)
        {
            double[] row = [.. Whole(n, 8).Select(factor => factor / 8.0)];
            var price = tiny * random.Next(0, 5) / 2;
            var isEqual = random.Next(4) == 0;
            Add(row, price, isEqual, slack: family != "met" && random.Next(3) == 0 ? size : 0);
            if (family is not ("repeated" or "nearly equal" or "huge prices")) continue;

            var apart = family == "repeated" ? 0 : Power(-36, -18);
            if (apart > 0) closest = Math.Min(closest, apart);
            var times = new[] { 1, 1, 2, 0.5, 3 }[random.Next(5)];
            double[] almost = [.. row.Zip(Whole(n, 3), (factor, change) => times * factor + apart * change)];
            if (family == "huge prices")
            {
                // the two prices cancel but for what the rows are apart: up to 2^36 * 2^-36
                price = 1 / apart;
                rows[^1] = rows[^1] with { Price = -times * price };
                Hold(rows.Count - 1);
            }

            Add(almost, price, isEqual, slack: 0);
        }

        double[] units = [.. x.Select(_ => family == "units" ? Power(-24, 24) : 1)];
        double[] shift = [.. x.Select(_ => family == "large constant" ? random.Next(0, 3) * Power(4, 34) : 0)];
        for (var i = 0; i < n; i++)
        {
            costs[i] += rows.Sum(row => row.Price * row.Factors[i])
                - hessian[i].Zip(x.Zip(shift, (value, by) => value + by), (bend, value) => bend * value).Sum();
        }

        // the mean of the halves stays as it is
        var apartBy = family == "halves" ? Math.ScaleB(1, -19) * hessian.Select((row, i) => row[i]).Min() : 0;
        return new ProvedProgram(
            [.. hessian.Select((row, i) => row.Select((bend, j) =>
                (bend + Math.Sign(i - j) * apartBy) / (units[i] * units[j])).ToArray())],
            [.. costs.Zip(units, (cost, unit) => cost / unit)],
            [.. rows.Select(row =>
            {
                var by = row.Factors.Zip(shift, (factor, value) => factor * value).Sum();
                return LinearConstraint.Between(
                    [.. row.Factors.Zip(units, (factor, unit) => factor / unit)], row.Lower + by, row.Upper + by);
            })],
            [.. lower.Select((limit, i) => (limit + shift[i]) * units[i])],
            [.. upper.Select((limit, i) => (limit + shift[i]) * units[i])],
            [.. x.Select((value, i) => (Fraction)value * (Fraction)units[i] + (Fraction)shift[i] * (Fraction)units[i])],
            [.. rows.Select(row => (Fraction)row.Price)])
        {
            // both of a pair can hold it, and then the last digits of their limits are divided by what they are apart
            PairDigits = closest < 1 ? 1e-14 / closest : 0
        };

        void Add(double[] factors, double price, bool isEqual, double slack)
        {
            var sum = factors.Zip(x, (factor, value) => factor * value).Sum();
            var isLeast = random.Next(2) == 0;
            rows.Add((
                factors,
                isEqual ? sum : isLeast ? sum - slack : double.NegativeInfinity,
                isEqual ? sum : isLeast ? double.PositiveInfinity : sum + slack,
                slack > 0 && !isEqual ? 0 : isLeast ? price : -price));
            Hold(rows.Count - 1);
        }

        // a price above 0 needs a lower limit that is met, and one below 0 an upper one
        void Hold(int k)
        {
            var (factors, _, _, price) = rows[k];
            var sum = factors.Zip(x, (factor, value) => factor * value).Sum();
            if (price > 0) rows[k] = rows[k] with { Lower = sum };
            if (price < 0) rows[k] = rows[k] with { Upper = sum };
        }
    }

    /// <summary>The least risk for a return, where the last asset is cash. Its variance is 0 or nearly so.</summary>
    private static IEnumerable<Question> Cash(Random random)
    {
        for (var i = 0; i < 300; i++)
        {
            var n = random.Next(3, 6);
            var variance = new[] { 0, 1e-34, 1e-26, 1e-20, 1e-14, 1e-9, 1e-6 }[random.Next(7)];
            var money = new[] { 1, 1000, 1e6, 1e9 }[random.Next(4)];
            double[] returns = [.. Enumerable.Range(0, n).Select(_ => random.Next(-2, 13) / 100.0)];
            var wanted = returns[^1] + new[] { 0, 0, -0.01, 0.01, 0.001 }[random.Next(5)];
            if (wanted > returns.Max()) wanted = returns[^1];

            var hessian = Covariance(random, n, variance);
            var (costs, lower) = (new double[n], new double[n]);
            double[] upper = [.. returns.Select(_ => money)];
            LinearConstraint[] rows =
            [
                LinearConstraint.Exactly([.. returns.Select(_ => 1.0)], money),
                LinearConstraint.AtLeast(returns, wanted * money),
            ];

            // where cash pays enough and has almost no risk, all goes there. All goes to one asset too if only that
            // pays enough. 0.06 * 1e6 is not quite 60000, so in fractions 1e-10 of something else can be right, or
            // nothing at all, and a double beside 1e6 does not show it
            var best = Array.IndexOf(returns, returns.Max());
            var isOnlyBest = wanted == returns[best] && returns.Count(paid => paid == wanted) == 1;
            if (isOnlyBest || (wanted <= returns[^1] && variance <= 1e-20))
            {
                var to = isOnlyBest ? best : n - 1;
                double[] all = [.. returns.Select((_, j) => j == to ? money : 0)];
                yield return Ask(
                    new { hessian = Matrix<double>.From(hessian), costs, rows, lower, upper },
                    q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Position,
                    known: all,
                    isRight: found => found.Zip(all).All(pair => Math.Abs(pair.First - pair.Second) <= 1e-14 * money));

                // p for each 1 of money and q for each 1 of return pay for the slopes H x: p + return * q is the slope
                // of what is held, and no more than that of the others. A tiny variance is then beside the rounding.
                // If cash pays more than is wanted, the return has no price
                double Slope(int j) => hessian[j][to] * money;
                var paid = Enumerable.Range(0, n).Where(j => wanted == returns[to] && returns[j] < returns[to])
                    .Select(j => (Slope(to) - Slope(j)) / (returns[to] - returns[j])).Append(0).Max();
                var held = new ProvedProgram(
                    hessian, costs, rows, lower, upper, [.. all.Select(x => (Fraction)x)],
                    [(Fraction)(Slope(to) - returns[to] * paid), (Fraction)paid])
                { Digits = 1e-14 };
                foreach (var question in held.Questions().Skip(1)) yield return question;
                continue;
            }

            // a few that rounding makes impossible in fractions are left out
            if (KnownProgram.Solve(hessian, costs, rows, lower, upper) is { } near
                && ProvedProgram.From(hessian, costs, rows, lower, upper, near.Lowest) is { } program)
            {
                // the returns are rounded, and so is what is wanted of them
                foreach (var question in (program with { Digits = 1e-14 }).Questions()) yield return question;
            }
        }
    }

    /// <summary>
    /// Along a way d the squares are 0, the costs go down, and no limit is ahead. So from any position that keeps the
    /// limits, the value falls without end.
    /// </summary>
    private static Question WithoutEnd(Random random)
    {
        var n = random.Next(2, 6);
        int[] Whole(int most) => [.. Enumerable.Range(0, n).Select(_ => random.Next(-most, most + 1))];
        static int Dot(int[] a, int[] b) => a.Zip(b, (x, y) => x * y).Sum();

        int[] way = [.. Enumerable.Range(0, n).Select(_ => random.Next(0, 4))];
        if (way.All(step => step == 0)) way[0] = 1;
        int[] start = [.. Enumerable.Range(0, n).Select(_ => random.Next(0, 5))];

        // z_j * e_i - z_i * e_j is at a right angle to z
        int[][] squares = [.. Enumerable.Range(0, random.Next(0, n + 1)).Select(_ =>
        {
            var (square, i, j) = (new int[n], random.Next(n), random.Next(n));
            if (i != j) (square[i], square[j]) = (way[j], -way[i]);
            return square;
        })];
        var costs = Whole(5);
        if (Dot(costs, way) >= 0) costs[Array.FindIndex(way, step => step > 0)] -= Dot(costs, way) + 1;
        LinearConstraint[] rows = [.. Enumerable.Range(0, random.Next(0, 4)).Select(_ =>
        {
            var row = Whole(3);
            double[] factors = [.. row];
            var ahead = Dot(row, way);
            return ahead == 0 ? LinearConstraint.Exactly(factors, Dot(row, start))
                : ahead > 0 ? LinearConstraint.AtLeast(factors, Dot(row, start) - random.Next(0, 3))
                : LinearConstraint.AtMost(factors, Dot(row, start) + random.Next(0, 3));
        })];

        return NoLowest(
            Endless,
            [.. Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j =>
                (double)squares.Sum(square => square[i] * square[j])).ToArray())],
            [.. costs], rows, [.. way.Zip(start, (step, at) => step > 0 ? double.PositiveInfinity : at + 1)]);
    }

    /// <summary>
    /// Constraints a . x >= b add up to 0 >= gap: the last one is what the others leave, and asks for a little more.
    /// </summary>
    private static Question Conflict(Random random)
    {
        var n = random.Next(2, 6);
        var (sum, limit) = (new double[n], 0.0);
        var rows = new List<LinearConstraint>();
        for (var k = random.Next(1, 4); k > 0; k--)
        {
            double[] row = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-4, 5))];
            var (least, times) = (random.Next(-5, 6), random.Next(1, 4));
            rows.Add(LinearConstraint.AtLeast(row, least));
            for (var i = 0; i < n; i++) sum[i] -= times * row[i];
            limit -= times * least;
        }

        // 2^-20 is about 1e-6
        rows.Add(LinearConstraint.AtLeast(sum, limit + Math.ScaleB(1, -random.Next(0, 21))));
        rows.Insert(0, LinearConstraint.AtMost([.. sum.Select(_ => 1.0)], 100));
        return NoLowest(
            Impossible,
            [.. Enumerable.Range(0, n).Select(i => sum.Select((_, j) => i == j ? random.Next(0, 3) : 0.0).ToArray())],
            [.. sum.Select(_ => (double)random.Next(-5, 6))], [.. rows], [.. sum.Select(_ => double.PositiveInfinity)]);
    }

    private static Question NoLowest(
        string why, double[][] hessian, double[] costs, LinearConstraint[] rows, double[] upper) => Ask(
        new { hessian = Matrix<double>.From(hessian), costs, rows, lower = new double[costs.Length], upper },
        q => QuadraticProgram.Minimize(q.hessian, q.costs, q.rows, q.lower, q.upper).Position, known: why);
}
