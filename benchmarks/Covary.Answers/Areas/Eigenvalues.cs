using Covary.Numerics.LinearAlgebra;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

internal sealed class Eigenvalues : IArea
{
    public string Name => "Eigenvalues";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);

        // S D S^-1 has the values D. S is a product of shears, which add one row to another, so all numbers are whole
        for (var i = 0; i < 600; i++)
        {
            var n = random.Next(2, 6);
            var unit = Math.Pow(10, i % 3 == 0 ? random.Next(-8, 9) : 0);
            double[] values = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-6, 7)).Order()];
            var a = Matrix<double>.Create(n, n, (row, column) => row == column ? values[row] : 0);
            for (var k = 0; k < 2 * n; k++)
            {
                var (from, to) = (random.Next(n), random.Next(n));
                if (from == to) continue;
                for (var j = 0; j < n; j++) a[to, j] += a[from, j];
                for (var j = 0; j < n; j++) a[j, from] -= a[j, to];
            }

            // rounding moves two equal values by about its root
            yield return Ask(
                new { a = unit * a }, q => Sorted(Eigen.Factorize(q.a)),
                known: values.Select(value => value * unit).ToArray(), within: 1e-4,
                isRight: found => found.Zip(values).All(pair => Math.Abs(pair.First / unit - pair.Second) < 1e-3));
        }

        // d on the diagonal, b above and c below: the values are d + 2 sqrt(b c) cos(k pi / (n + 1))
        var grid =
            from n in new[] { 2, 3, 5, 8, 12 }
            from below in new[] { 1, 1e-2, 1e-4, 1e-6, 1e-8 }
            from unit in new[] { 1e-6, 1, 1e6 }
            select (n, below, unit);
        foreach (var (n, below, unit) in grid)
        {
            var a = Matrix<double>.Create(
                n, n, (i, j) => i == j || j == i + 1 ? unit : i == j + 1 ? below * unit : 0);
            double[] known = [.. Enumerable.Range(1, n)
                .Select(k => unit * (1 + 2 * Math.Sqrt(below) * Math.Cos(k * Math.PI / (n + 1)))).Order()];
            yield return Ask(new { a }, q => Sorted(Eigen.Factorize(q.a)), known);
            if (below == 1) yield return Ask(new { a }, q => Sorted(SymmetricEigen<double>.Factorize(q.a)), known);
        }

        // a block that is tiny beside the others, and a column of 0 or of rounding
        foreach (var size in new[] { 1, 1e-5, 1e-10, 1e-20, 0 })
        {
            yield return Ask(
                new { a = Matrix<double>.From([[1, 0, 0], [0, size, size], [0, 0, 2 * size]]) },
                q => Sorted(Eigen.Factorize(q.a)), known: new[] { size, 2 * size, 1 }.Order().ToArray());
            yield return Ask(
                new { a = Matrix<double>.From([[1, 2, 0], [3, 4, 0], [1, 1, size * (0.1 + 0.2 - 0.3)]]) },
                q => Sorted(Eigen.Factorize(q.a)));
        }
    }

    /// <summary>The real parts, because all of these values are real.</summary>
    private static double[] Sorted(Eigen eigen) =>
        [.. eigen.Values.ToArray().Select(value => value.Real).Order()];

    private static double[] Sorted(SymmetricEigen<double> eigen) => [.. eigen.Values.ToArray().Order()];
}
