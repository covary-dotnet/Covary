using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Answers.Question;

namespace Covary.Answers.Areas;

/// <summary>A x = b, where x and A are whole numbers times powers of 2, so that b is exact.</summary>
internal sealed class LinearSystems : IArea
{
    public string Name => "Linear systems";

    public IEnumerable<Question> Questions()
    {
        var random = new Random(1);
        for (var i = 0; i < 600; i++)
        {
            // three times in four each row and column has a unit of its own
            var n = random.Next(2, 9);
            var most = i % 4 == 0 ? 0 : 20;
            double[] rowUnits = [.. Enumerable.Range(0, n).Select(_ => Math.ScaleB(1, random.Next(-most, most + 1)))];
            double[] units = [.. Enumerable.Range(0, n).Select(_ => Math.ScaleB(1, random.Next(-most, most + 1)))];

            // L U, with whole numbers and no 0 on the diagonal of U, always has an answer
            var l = Matrix<double>.Create(n, n, (row, j) => row == j ? 1 : row > j ? random.Next(-2, 3) : 0);
            var u = Matrix<double>.Create(
                n, n, (row, j) => row == j ? random.Next(1, 4) : row < j ? random.Next(-3, 4) : 0);
            var a = l * u;

            // now and then the last row is nearly the sum of the others, or is the sum
            if (i % 3 == 0)
            {
                var own = i % 9 == 0 ? 0 : Math.ScaleB(1, -random.Next(1, 40));
                for (var j = 0; j < n; j++)
                {
                    a[n - 1, j] = Enumerable.Range(0, n - 1).Sum(row => a[row, j]) + (j == n - 1 ? own : 0);
                }
            }

            double[] x = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-9, 10))];
            double[] b = [.. Enumerable.Range(0, n).Select(row =>
                rowUnits[row] * Enumerable.Range(0, n).Sum(j => a[row, j] * x[j]))];
            yield return Ask(
                new { a = Matrix<double>.Create(n, n, (row, j) => a[row, j] * rowUnits[row] / units[j]), b },
                q => Lu<double>.Factorize(q.a).Solve(q.b),
                known: i % 9 == 0 ? NoAnswer : x.Zip(units, (value, unit) => value * unit).ToArray(),
                isRight: found => IsNear([.. found.Zip(units, (value, unit) => value / unit)], x));
        }

        // variables that move together, but for a small part of their own
        for (var i = 0; i < 300; i++)
        {
            var n = random.Next(2, 9);
            var own = Math.ScaleB(1, -random.Next(0, 36));
            double[] shared = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-3, 4))];
            double[] x = [.. Enumerable.Range(0, n).Select(_ => (double)random.Next(-9, 10))];
            var sum = shared.Zip(x, (s, value) => s * value).Sum();
            var a = Matrix<double>.Create(n, n, (row, j) => shared[row] * shared[j] + (row == j ? own : 0));
            double[] b = [.. x.Select((value, row) => shared[row] * sum + own * value)];
            Func<double[], bool> isRight = found => IsNear(found, x);
            yield return Ask(new { a, b }, q => Cholesky<double>.Factorize(q.a).Solve(q.b), x, isRight: isRight);
            yield return Ask(new { a, b }, q => Qr<double>.Factorize(q.a).SolveClosest(q.b), x, isRight: isRight);
            yield return Ask(new { a }, q => Svd<double>.Factorize(q.a).Rank);
        }

        // y = intercept + slope * x and 1 + x + x^2 + x^3, in whole numbers. Far from 0, the first number is a tiny
        // part of y, and easily lost
        foreach (var start in new[] { 0, 2000, 45_000, 1e6, 1e8, 1.7e9 })
            foreach (var n in new[] { 4, 25 })
            {
                double[] x = [.. Enumerable.Range(0, n).Select(i => start + i)];
                foreach (var (intercept, slope) in new[] { (5.0, 1.0), (-3, 7), (2, 0), (0, -4) })
                {
                    double[] line = [intercept, slope];
                    var a = Matrix<double>.Create(n, 2, (i, j) => j == 0 ? 1 : x[i]);
                    double[] y = [.. x.Select(v => intercept + slope * v)];
                    yield return Ask(
                        new { a, b = y }, q => Qr<double>.Factorize(q.a).SolveClosest(q.b), line,
                        isRight: found => IsEachNear(found, line));
                    yield return Ask(new { x, y }, q => LinearRegression.Fit(q.x, q.y).Intercept, intercept,
                        isRight: found => IsEachNear(found, [intercept]));
                }

                if (start > 45_000) continue; // where x^3 is no longer exact
                double[] ones = [1, 1, 1, 1];
                var powers = Matrix<double>.Create(n, 4, (i, j) => Math.Pow(x[i], j));
                yield return Ask(
                    new { a = powers, b = x.Select(v => 1 + v * (1 + v * (1 + v))).ToArray() },
                    q => Qr<double>.Factorize(q.a).SolveClosest(q.b), ones, isRight: found => IsEachNear(found, ones));
            }

        // a covariance whose halves differ by a little. A small difference is rounding, and a large one is a mistake
        foreach (var unit in new[] { 1e-6, 1, 1e6 })
            for (var power = -16; power <= -1; power++)
            {
                var other = 0.5 + Math.Pow(10, power);
                var a = Matrix<double>.From([[2 * unit, 0.5 * unit], [other * unit, 1 * unit]]);
                yield return Ask(new { a }, q => Cholesky<double>.Factorize(q.a).LogDeterminant);
                yield return Ask(new { a }, q => SymmetricEigen<double>.Factorize(q.a).Values);
            }
    }

    private static bool IsEachNear(double[] found, double[] x) =>
        found.Zip(x).All(pair => Math.Abs(pair.First - pair.Second) <= 1e-6 * Math.Max(1, Math.Abs(pair.Second)));

    /// <summary>The solvers throw if rounding can move x by a tenth.</summary>
    private static bool IsNear(double[] found, double[] x) =>
        found.Zip(x).All(pair => Math.Abs(pair.First - pair.Second) <= 0.1 * x.Max(Math.Abs));
}
