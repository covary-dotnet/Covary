using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>Linear and quadratic programs, against every point where the lowest value can be.</summary>
public class ProgramRules
{
    [Fact]
    public void LinearProgram_WhenSmall_FindsTheLowestCorner() =>
        Property.ForAll(SmallProgram.Linear, program => AssertIsLowest(program, (constraints, lower, upper) =>
        {
            var result = LinearProgram.Minimize(program.Costs, constraints, lower, upper);
            return (result.Position, result.Value);
        })).CheckOn(100, turns: 3);

    [Fact]
    public void QuadraticProgram_WhenSmall_FindsTheLowestPoint() =>
        Property.ForAll(SmallProgram.Quadratic, AssertFindsTheLowestPoint).CheckOn(100, turns: 6);

    internal static void AssertFindsTheLowestPoint(SmallProgram program) =>
        AssertIsLowest(program, (constraints, lower, upper) =>
        {
            var hessian = Matrix<double>.From(program.Hessian);
            var result = QuadraticProgram.Minimize(hessian, program.Costs, constraints, lower, upper);
            return (result.Position, result.Value);
        });

    private static void AssertIsLowest(
        SmallProgram program, Func<LinearConstraint[], double[], double[], (Vector<double>, double)> minimize)
    {
        LinearConstraint[] constraints = [.. program.Limits.Select(limit => limit.Kind switch
        {
            "AtMost" => LinearConstraint.AtMost(limit.Factors, limit.Value),
            "AtLeast" => LinearConstraint.AtLeast(limit.Factors, limit.Value),
            _ => LinearConstraint.Exactly(limit.Factors, limit.Value)
        })];
        var lower = new double[program.Costs.Length];
        double[] upper = [.. lower.Select(_ => SmallProgram.Most)];
        var expected = LowestInFractions(program);
        Property.Cover(expected is null, 20, "no point keeps every limit");
        var hasFractions = program.Limits.Any(limit => !limit.Factors.All(double.IsInteger));
        Property.Cover(hasFractions, 20, "almost parallel, or a small factor");

        if (expected is null)
        {
            var error = Assert.Throws<CalculationException>(() => minimize(constraints, lower, upper));
            Assert.StartsWith("These cannot all be true", error.Message);
            return;
        }

        var (position, value) = minimize(constraints, lower, upper);
        // a limit may be missed by 1e-9, and where two are almost parallel that can move the value 100 times as far
        Assert.Equal(expected.Value.ToDouble(), value, 1e-7);
        for (var i = 0; i < position.Length; i++) Assert.InRange(position[i], lower[i], upper[i]);
        foreach (var constraint in constraints)
        {
            var sum = Vector<double>.From(constraint.Factors).Dot(position);
            Assert.InRange(sum, constraint.Lower - 1e-9, constraint.Upper + 1e-9);
        }
    }

    /// <summary>The lowest value, or null if no point keeps every limit.</summary>
    /// <remarks>
    /// At the lowest point some limits a . x = c are met, and they hold it there: H * x + costs = sum(price * a), as
    /// Lagrange found. One of the lowest points is the only one that solves these equations for the limits that it
    /// meets. So solve them for every set of limits, leave out what breaks another limit, and take the lowest.
    /// </remarks>
    private static Fraction? LowestInFractions(SmallProgram program)
    {
        var n = program.Costs.Length;
        Fraction[] costs = [.. program.Costs.Select(cost => (Fraction)cost)];
        Fraction[][] hessian = [.. program.Hessian.Select(row => row.Select(value => (Fraction)value).ToArray())];
        var limits = AsAtMost(program);

        Fraction? lowest = null;
        for (var set = 0; set < 1 << limits.Count; set++)
        {
            // each binary digit of set says whether one limit is in it. More than n have no single solution
            if (int.PopCount(set) > n) continue;
            var met = limits.Where((_, k) => (set >> k & 1) == 1).ToArray();

            // [H, -A^T; A, 0] * [x; prices] = [-costs; c]
            var size = n + met.Length;
            var equations = new Fraction[size][];
            for (var i = 0; i < n; i++)
            {
                equations[i] = [.. hessian[i], .. met.Select(limit => -limit.A[i]), -costs[i]];
            }

            for (var k = 0; k < met.Length; k++)
            {
                equations[n + k] = [.. met[k].A, .. new Fraction[met.Length], met[k].C];
            }

            if (Solve(equations) is not { } solution) continue;
            var x = solution[..n];
            if (limits.Any(limit => Dot(limit.A, x) > limit.C)) continue;

            var value = Dot(costs, x) + Dot(x, [.. hessian.Select(row => Dot(row, x))]) / 2;
            if (lowest is null || value < lowest) lowest = value;
        }

        return lowest;
    }

    /// <summary>Each limit as a . x at most c, with those of the inputs. One that is exact becomes two.</summary>
    private static List<(Fraction[] A, Fraction C)> AsAtMost(SmallProgram program)
    {
        var limits = new List<(Fraction[], Fraction)>();
        foreach (var limit in program.Limits)
        {
            Fraction[] a = [.. limit.Factors.Select(factor => (Fraction)factor)];
            var c = (Fraction)limit.Value;
            if (limit.Kind != "AtLeast") limits.Add((a, c));
            if (limit.Kind != "AtMost") limits.Add(([.. a.Select(factor => -factor)], -c));
        }

        for (var i = 0; i < program.Costs.Length; i++)
        {
            var one = new Fraction[program.Costs.Length];
            one[i] = 1;
            limits.Add((one, (Fraction)SmallProgram.Most));
            limits.Add(([.. one.Select(factor => -factor)], 0));
        }

        return limits;
    }

    /// <summary>Gaussian elimination. The last column is the right-hand side. Null without a single solution.</summary>
    private static Fraction[]? Solve(Fraction[][] rows)
    {
        for (var column = 0; column < rows.Length; column++)
        {
            var pivot = Array.FindIndex(rows, column, row => row[column] != 0);
            if (pivot < 0) return null;
            (rows[column], rows[pivot]) = (rows[pivot], rows[column]);

            for (var i = 0; i < rows.Length; i++)
            {
                if (i == column || rows[i][column] == 0) continue;
                var factor = rows[i][column] / rows[column][column];
                rows[i] = [.. rows[i].Zip(rows[column], (value, above) => above == 0 ? value : value - factor * above)];
            }
        }

        return [.. rows.Select((row, i) => row[^1] / row[i])];
    }

    private static Fraction Dot(Fraction[] a, Fraction[] b) =>
        a.Zip(b, (p, q) => p * q).Aggregate((Fraction)0, (sum, term) => sum + term);
}
