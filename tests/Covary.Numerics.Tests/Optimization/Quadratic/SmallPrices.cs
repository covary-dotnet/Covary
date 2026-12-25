namespace Covary.Numerics.Tests.Optimization.Quadratic;

/// <summary>
/// About the smallest shadow prices that explain the derivatives H x + c at a position. They only say how large prices
/// have to be there, so that huge ones that cancel can be told from huge ones that are needed.
/// </summary>
/// <remarks>
/// For the inputs between their limits, A^T y = H x + c has to hold. Gaussian elimination takes the largest factor that
/// is left each time, and stops as soon as nothing is left to explain. So of two constraints that are nearly the same
/// it takes one, and the other only if their difference has something to explain.
/// </remarks>
internal static class SmallPrices
{
    public static double[] At(QuadraticCase program, double[] x)
    {
        var (n, m) = (program.Inputs, program.Rows.Length);
        double[] gradient = [.. Enumerable.Range(0, n).Select(i => program.Costs[i]
            + Enumerable.Range(0, n).Sum(j => (program.Hessian[i][j] + program.Hessian[j][i]) / 2 * x[j]))];
        bool[] isUsed = [.. program.Rows.Select(row => IsMet(row, x))];
        bool[] isExplained = [.. x.Select((at, i) => at > program.Lower[i] && at < program.Upper[i])];
        var largest = new double[m];

        // a price with the wrong sign has to go, and an input that would leave its limit has to be explained too
        for (var round = 0; round < n + m; round++)
        {
            var prices = Solve(
                program, [.. Where(isExplained)], [.. Where(isUsed)], gradient);
            for (var k = 0; k < m; k++) largest[k] = Math.Max(largest[k], Math.Abs(prices[k]));

            var isDone = true;
            for (var k = 0; k < m; k++)
            {
                var (row, isWrong) = (program.Rows[k], false);
                if (prices[k] > 0) isWrong = !IsNear(row, x, row.Lower);
                if (prices[k] < 0) isWrong = !IsNear(row, x, row.Upper);
                if (isWrong) isUsed[k] = isDone = false;
            }

            for (var i = 0; i < n; i++)
            {
                if (isExplained[i] || program.Lower[i] == program.Upper[i]) continue;
                double[] terms = [gradient[i], .. prices.Select((price, k) => -price * program.Rows[k].Factors[i])];
                var (left, room) = (terms.Sum(), 1e-13 * terms.Sum(Math.Abs));
                if (x[i] == program.Lower[i] ? left >= -room : left <= room) continue;
                (isExplained[i], isDone) = (true, false);
            }

            if (isDone) break;
        }

        return largest;
    }

    private static double[] Solve(QuadraticCase program, int[] inputs, int[] rows, double[] gradient)
    {
        // an equation for each input: its factors, and what they have to add up to. A unit for each row and each input
        // brings the factors near 1
        double[][] left = [.. inputs.Select(i => rows.Select(k => program.Rows[k].Factors[i]).ToArray())];
        var rowUnits = rows.Select(_ => 1.0).ToArray();
        double[] right = [.. inputs.Select(i => gradient[i])];
        for (var sweep = 0; sweep < 4; sweep++)
        {
            for (var i = 0; i < inputs.Length; i++)
            {
                var unit = MiddleOf(left[i]);
                right[i] /= unit;
                for (var k = 0; k < rows.Length; k++) left[i][k] /= unit;
            }

            for (var k = 0; k < rows.Length; k++)
            {
                var unit = MiddleOf([.. left.Select(equation => equation[k])]);
                rowUnits[k] *= unit;
                foreach (var equation in left) equation[k] /= unit;
            }
        }

        double[] sizes = [.. right.Select(Math.Abs)];
        var pivots = new List<(int Input, int Row)>();
        while (true)
        {
            var open = Enumerable.Range(0, inputs.Length).Except(pivots.Select(pivot => pivot.Input)).ToArray();
            var free = Enumerable.Range(0, rows.Length).Except(pivots.Select(pivot => pivot.Row)).ToArray();
            if (open.All(i => Math.Abs(right[i]) <= 1e-14 * sizes[i]) || free.Length == 0) break;

            var (input, row) = open.SelectMany(i => free.Select(k => (i, k))).MaxBy(at => Math.Abs(left[at.i][at.k]));
            if (Math.Abs(left[input][row]) < 1e-13) break;

            pivots.Add((input, row));
            for (var i = 0; i < inputs.Length; i++)
            {
                if (i == input) continue;
                var factor = left[i][row] / left[input][row];
                if (factor == 0) continue;
                for (var k = 0; k < rows.Length; k++) left[i][k] -= factor * left[input][k];
                left[i][row] = 0;
                right[i] -= factor * right[input];
                sizes[i] = Math.Max(sizes[i], Math.Abs(factor) * sizes[input]);
            }
        }

        var prices = new double[program.Rows.Length];
        foreach (var (input, row) in pivots) prices[rows[row]] = right[input] / left[input][row] / rowUnits[row];
        return prices;
    }

    // between the largest and the smallest that is not 0
    private static double MiddleOf(double[] factors)
    {
        double[] sizes = [.. factors.Where(factor => factor != 0).Select(Math.Abs)];
        return sizes.Length == 0 ? 1 : Math.Sqrt(sizes.Max()) * Math.Sqrt(sizes.Min());
    }

    private static bool IsMet(Row row, double[] x) => IsNear(row, x, row.Lower) || IsNear(row, x, row.Upper);

    private static bool IsNear(Row row, double[] x, double limit)
    {
        if (double.IsInfinity(limit)) return false;
        double[] terms = [-limit, .. row.Factors.Select((factor, i) => factor * x[i])];
        return Math.Abs(terms.Sum()) <= 1e-13 * terms.Sum(Math.Abs);
    }

    private static IEnumerable<int> Where(bool[] holds) => Enumerable.Range(0, holds.Length).Where(k => holds[k]);
}
