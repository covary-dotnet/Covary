using Covary.Numerics.Optimization;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>Programs that are small enough to try every position, in whole numbers, which are exact.</summary>
internal sealed class IntegerPrograms : IArea
{
    private sealed record Row(long[] Factors, long Lower, long Upper);

    public string Name => "Integer programs";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        for (var i = 0; i < 800; i++)
        {
            var n = random.Next(2, 4);
            Row[] rows = [.. Enumerable.Range(0, random.Next(1, 5)).Select(_ => random.Next(2) == 0
                ? new Row(Whole(random, n, 5), long.MinValue, random.Next(-5, 40))
                : new Row(Whole(random, n, 5), random.Next(-5, 40), long.MaxValue))];

            // whole costs, or costs in cents, where two answers can be 0.01 apart
            yield return i % 2 == 0 ? Smallest(Whole(random, n, 5), rows, top: 6)
                : Smallest(Whole(random, n, 500), rows, top: 6, unit: 0.01);
        }

        // factors up to 1e12, and a limit on or 1 below a position
        for (var i = 0; i < 500; i++)
        {
            Row[] rows = [.. Enumerable.Range(0, random.Next(1, 3)).Select(k =>
            {
                long[] factors = [random.NextInt64(1, 1_000_000_000_000), random.NextInt64(1, 1_000_000_000_000)];
                var limit = factors.Sum(factor => factor * random.Next(0, 4)) - random.Next(0, 2);
                return new Row(factors, k == 0 ? limit : long.MinValue, limit);
            })];
            yield return Smallest(Whole(random, 2, 5), rows, top: 3);
        }

        // sums along almost the same line, so that large terms cancel
        for (var i = 0; i < 1000; i++)
        {
            var (a, b, x, y) = (random.Next(20, 60), random.Next(20, 60), random.Next(0, 41), random.Next(0, 41));
            Row[] rows = [.. Enumerable.Range(0, random.Next(2, 4)).Select(_ =>
            {
                var times = random.Next(5, 120);
                var tilt = random.Next(2) == 0 ? 0 : 2;
                long[] factors =
                    [times * a + random.Next(-tilt, tilt + 1), -times * b + random.Next(-tilt, tilt + 1)];
                var at = factors[0] * x + factors[1] * y;
                return random.Next(3) switch
                {
                    0 => new Row(factors, long.MinValue, at + random.Next(0, 4)),
                    1 => new Row(factors, at - random.Next(0, 4), long.MaxValue),
                    _ => new Row(factors, at, at),
                };
            })];
            yield return Smallest(Whole(random, 2, 3), rows, top: 40);
        }

        // size * (x - y) <= limit means x - y <= -1, for a limit from -size up to just below 0
        foreach (var size in new[] { 1, 1e3, 1e6, 1e9, 1e11, 1e12 })
            foreach (var limit in new[] { -0.9, -0.5, -0.05, -1e-3 })
            {
                yield return Ask(
                    new
                    {
                        gains = new double[] { 1, -1 },
                        rows = new[] { LinearConstraint.AtMost([size, -size], limit) },
                        lower = new double[] { 0, 0 },
                        upper = new double[] { 3, 3 },
                    },
                    q => IntegerProgram.Maximize(q.gains, q.rows, q.lower, q.upper).Value, known: -1);
            }
    }

    private static Question Smallest(long[] costs, Row[] rows, int top, double unit = 1)
    {
        long? best = null;
        var x = new long[costs.Length];
        Try(0);

        LinearConstraint[] constraints = [.. rows.Select(row =>
        {
            double[] factors = [.. row.Factors.Select(factor => (double)factor)];
            return row.Lower == row.Upper ? LinearConstraint.Exactly(factors, row.Upper)
                : row.Lower == long.MinValue ? LinearConstraint.AtMost(factors, row.Upper)
                : LinearConstraint.AtLeast(factors, row.Lower);
        })];
        return Ask(
            new
            {
                costs = costs.Select(cost => cost * unit).ToArray(),
                rows = constraints,
                lower = new double[costs.Length],
                upper = costs.Select(_ => (double)top).ToArray(),
            },
            q => IntegerProgram.Minimize(q.costs, q.rows, q.lower, q.upper).Value,
            known: best is null ? NoAnswer : (double)best * unit);

        void Try(int i)
        {
            if (i < x.Length)
            {
                for (x[i] = 0; x[i] <= top; x[i]++) Try(i + 1);
                return;
            }

            if (!rows.All(row => Sum(row.Factors) >= row.Lower && Sum(row.Factors) <= row.Upper)) return;
            best = Math.Min(best ?? long.MaxValue, Sum(costs));
        }

        long Sum(long[] factors) => factors.Zip(x, (factor, value) => factor * value).Sum();
    }

    private static long[] Whole(Random random, int count, int most) =>
        [.. Enumerable.Range(0, count).Select(_ => (long)random.Next(-most, most + 1))];
}
