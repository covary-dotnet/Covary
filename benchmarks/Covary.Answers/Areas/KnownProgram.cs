using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Answers.Areas;

/// <summary>A linear or quadratic program with its lowest point, which Covary has no part in.</summary>
internal sealed record KnownProgram(
    double[][] Hessian, double[] Costs, LinearConstraint[] Constraints, double[] Lower, double[] Upper, double[] Lowest)
{
    /// <summary>
    /// Chooses the lowest point x first. With whole prices p of the constraints, and m >= 0 for an input that stays at
    /// 0, the costs c = A^T p + m - H x make it the lowest.
    /// </summary>
    public static KnownProgram Draw(Random random, string kind)
    {
        var n = random.Next(2, 6);
        double Power(int least) => Math.ScaleB(1, -random.Next(0, least + 1));

        // powers of 2, so that the sums below are exact or nearly so
        var price = kind is "small" or "cancel" ? Power(kind == "small" ? 40 : 20) : 1;
        double[] units = [.. Enumerable.Range(0, n).Select(_ => kind == "small" ? Power(20) : 1)];
        var large = kind == "cancel" ? Math.ScaleB(1, random.Next(7, 28)) : 0;
        double[] x = [.. Enumerable.Range(0, n).Select(_ =>
            large > 0 && random.Next(3) == 0 ? large * random.Next(1, 4) + random.Next(0, 3)
            : random.Next(100) < (kind == "zero" ? 65 : 30) ? 0
            : random.Next(1, 10))];

        // H = G G^T, which has a flat direction where G has fewer columns than rows
        var columns = kind == "linear" ? 0 : kind == "flat" ? random.Next(1, n) : n + 1;
        int[][] g = [.. x.Select(_ => Whole(random, columns, 2))];
        var ridge = kind == "flat" && random.Next(4) > 0 ? Power(40) : 0;
        double[][] hessian = [.. g.Select((row, i) => g.Select((other, j) =>
            (row.Zip(other, (a, b) => a * b).Sum() + (i == j ? ridge : 0)) * units[i] * units[j]).ToArray())];

        var constraints = new List<LinearConstraint>();
        double[] costs = [.. x.Select((_, i) =>
            (x[i] == 0 && random.Next(2) == 0 ? random.Next(1, 6) * price : 0) - Dot(hessian[i], x))];
        for (var k = random.Next(1, 5); k > 0; k--)
        {
            double[] factors = [.. Whole(random, n, 3)];
            if (factors.All(factor => factor == 0)) factors[0] = 1;

            var value = Dot(factors, x);
            var paid = random.Next(3) == 0 ? 0 : random.Next(1, 6) * price;
            var type = random.Next(5);
            constraints.Add(type switch
            {
                0 => LinearConstraint.Exactly(factors, value),
                1 => LinearConstraint.AtLeast(factors, value),
                2 => LinearConstraint.AtMost(factors, value),
                3 => LinearConstraint.AtLeast(factors, value - random.Next(1, 4)),
                _ => LinearConstraint.AtMost(factors, value + random.Next(1, 4)),
            });

            // a constraint that is not met exactly has no price
            for (var i = 0; i < n && type < 3; i++) costs[i] += (type == 2 ? -paid : paid) * factors[i];
        }

        double[] upper = [.. x.Select(_ => random.Next(3) == 0 ? Math.Max(20, 4 * large) : double.PositiveInfinity)];
        return new KnownProgram(hessian, costs, [.. constraints], new double[n], upper, x);
    }

    /// <summary>
    /// Finds the lowest point by trying every set of limits that can hold it back, or null if nothing meets them all.
    /// Each input needs an upper limit, or a constraint that keeps it from growing.
    /// </summary>
    public static KnownProgram? Solve(
        double[][] hessian, double[] costs, LinearConstraint[] constraints, double[] lower, double[] upper)
    {
        var n = costs.Length;
        var fixedAt = new double?[n];
        var rows = new List<(double[] Factors, double Value)>();
        KnownProgram? best = null;
        ChooseInput(0);
        return best;

        void ChooseInput(int i)
        {
            if (i == n)
            {
                ChooseConstraint(0);
                return;
            }

            foreach (var limit in new double?[] { null, lower[i], upper[i] }.Distinct())
            {
                if (limit == double.PositiveInfinity) continue;
                fixedAt[i] = limit;
                ChooseInput(i + 1);
            }
        }

        void ChooseConstraint(int k)
        {
            if (k == constraints.Length)
            {
                Try();
                return;
            }

            var constraint = constraints[k];
            if (constraint.Lower != constraint.Upper) ChooseConstraint(k + 1);
            foreach (var value in new[] { constraint.Lower, constraint.Upper }.Distinct().Where(double.IsFinite))
            {
                rows.Add((constraint.Factors.ToArray(), value));
                ChooseConstraint(k + 1);
                rows.RemoveAt(rows.Count - 1);
            }
        }

        // the slopes of the free inputs are 0, less what the constraints pay: H x + c - A^T p = 0 and A x = value
        void Try()
        {
            int[] free = [.. Enumerable.Range(0, n).Where(i => fixedAt[i] is null)];
            if (rows.Count > free.Length) return;

            double AtLimits(double[] factors) => factors.Select((factor, j) => factor * (fixedAt[j] ?? 0)).Sum();
            double[][] equations =
            [
                .. free.Select(i => (double[])
                    [.. free.Select(j => hessian[i][j]), .. rows.Select(row => -row.Factors[i]),
                        -costs[i] - AtLimits(hessian[i])]),
                .. rows.Select(row => (double[])
                    [.. free.Select(j => row.Factors[j]), .. rows.Select(_ => 0.0), row.Value - AtLimits(row.Factors)]),
            ];
            if (Eliminate(equations) is not { } solution) return;

            double[] x = [.. fixedAt.Select((limit, i) => limit ?? solution[Array.IndexOf(free, i)])];
            var candidate = new KnownProgram(hessian, costs, constraints, lower, upper, x);
            if (candidate.IsInside(x, within: 1e-14) && best?.Above(x) is null or < 0) best = candidate;
        }
    }

    // each row holds its factors and then its value. Null if they have no single answer
    private static double[]? Eliminate(double[][] rows)
    {
        var n = rows.Length;
        foreach (var row in rows)
        {
            var largest = row[..n].Max(Math.Abs);
            if (largest == 0) return null;
            for (var j = 0; j <= n; j++) row[j] /= largest;
        }

        for (var k = 0; k < n; k++)
        {
            var pivot = Enumerable.Range(k, n - k).MaxBy(i => Math.Abs(rows[i][k]));
            (rows[k], rows[pivot]) = (rows[pivot], rows[k]);
            if (Math.Abs(rows[k][k]) < 1e-11) return null;

            for (var i = 0; i < n; i++)
            {
                if (i == k) continue;
                var factor = rows[i][k] / rows[k][k];
                for (var j = k; j <= n; j++) rows[i][j] -= factor * rows[k][j];
            }
        }

        return [.. rows.Select((row, i) => row[n] / row[i])];
    }

    public Matrix<double> HessianMatrix => Matrix<double>.From(Hessian);

    /// <summary>
    /// Another point can be as low, so this compares the values, to 1e-11 of their terms. The last digits of a large
    /// input can also move the others, and that costs up to their slopes c + H x, here or there.
    /// </summary>
    public bool IsLowest(double[] found)
    {
        var steepest = Hessian.SelectMany((row, i) =>
            new[] { Math.Abs(Costs[i] + Dot(row, Lowest)), Math.Abs(Costs[i] + Dot(row, found)) }).Max();
        var allowed = 1e-11 * Math.Max(SizeAt(found), SizeAt(Lowest)) + 1e-14 * Lowest.Max(Math.Abs) * steepest;

        return IsInside(found, within: 1e-12) && Above(found) <= allowed;
    }

    /// <summary>
    /// f(y) - f(x) = (c + H x) . d + d . H d / 2 for the way d = y - x. It keeps the digits that a difference of two
    /// values would lose.
    /// </summary>
    private double Above(double[] found)
    {
        double[] way = [.. found.Zip(Lowest, (y, x) => y - x)];
        double[] slopes = [.. Hessian.Select((row, i) => Costs[i] + Dot(row, Lowest))];
        double[] bends = [.. Hessian.Select(row => Dot(row, way))];
        return Dot(slopes, way) + Dot(way, bends) / 2;
    }

    private bool IsInside(double[] x, double within) =>
        Constraints.All(constraint => IsMet(constraint, x, within))
        && Enumerable.Range(0, x.Length).All(i => x[i] >= Lower[i] - within && x[i] <= Upper[i] * (1 + within));

    // misses its limit by no more than this share of its terms
    private static bool IsMet(LinearConstraint constraint, double[] x, double within)
    {
        var (sum, size) = (0.0, 1.0);
        for (var i = 0; i < x.Length; i++)
        {
            sum += constraint.Factors[i] * x[i];
            size = Math.Max(size, Math.Abs(constraint.Factors[i] * x[i]));
        }

        return sum >= constraint.Lower - within * size && sum <= constraint.Upper + within * size;
    }

    private double SizeAt(double[] y) => y.Select((value, i) => Math.Abs(Costs[i] * value)
        + Hessian[i].Zip(y, (bend, other) => Math.Abs(value * bend * other)).Sum() / 2).Sum();

    private static int[] Whole(Random random, int count, int most) =>
        [.. Enumerable.Range(0, count).Select(_ => random.Next(-most, most + 1))];

    private static double Dot(double[] a, double[] b) => a.Zip(b, (x, y) => x * y).Sum();
}
