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
}
