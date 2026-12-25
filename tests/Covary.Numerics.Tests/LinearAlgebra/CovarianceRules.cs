using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// PivotedCholesky promises R * R^T = A to 10 times the tolerance, and may only refuse what is not a covariance.
/// </summary>
public class CovarianceRules
{
    /// <summary>Above 0 for a covariance, 0 if one variable follows from the others, and below 0 for neither.</summary>
    private static Generator<double> Weak { get; } = Generate.Build(
        Generate.Elements(1, 0, -1, -1), Generate.Between(-40, 0), (sign, power) => Math.ScaleB(sign, power));

    [Fact]
    public void PivotedCholesky_ForAnyTolerance_KeepsToItOrRefuses() =>
        Property.ForAll(
            KnownFactors.Draw(Generate.Constant(true), Weak, unit: 0),
            Generate.Tuple(Generate.Between(-43, -10), Generate.Elements(0, 0.5, 100)),
            HardNumbers.Unit,
            (known, drawn, unit) =>
            {
                var (power, halves) = drawn;
                var a = known.A() * unit;
                var n = known.Size;
                var largest = a.Diagonal().ToArray().Max();
                if (largest <= 0) return; // one row, that is 0 or less
                var tolerance = Math.ScaleB(largest, power);
                for (var i = 0; i < n; i++)
                {
                    for (var j = i + 1; j < n; j++) a[i, j] += halves * tolerance;
                }

                Property.Cover(known.Weak == 0, 15, "a variable that follows from the others");
                Property.Cover(MustRefuse(known, unit, tolerance), 10, "not a covariance");
                Property.Cover(halves == 100 && n > 1, 20, "halves that differ by more than the tolerance");

                if (halves > 1 && n > 1)
                {
                    Assert.Throws<ArgumentException>(() => PivotedCholesky<double>.Factorize(a, tolerance));
                    return;
                }

                if (MustRefuse(known, unit, tolerance))
                {
                    Assert.Throws<CalculationException>(() => PivotedCholesky<double>.Factorize(a, tolerance));
                    return;
                }

                if (known.Weak < 0) return; // so close to a covariance that both are right
                var pivoted = PivotedCholesky<double>.Factorize(a, tolerance);

                Assert.InRange(pivoted.Rank, 0, known.Weak == 0 ? n - 1 : n);
                var axes = Matrix<double>.Identity(n);
                var columns = Enumerable.Range(0, pivoted.Rank).Select(k => pivoted.Multiply(axes.Row(k))).ToArray();
                var room = 10 * tolerance + 1e-15 * n * largest;
                for (var i = 0; i < n; i++)
                {
                    for (var j = 0; j <= i; j++) Assert.Equal(a[i, j], columns.Sum(r => r[i] * r[j]), room);
                }
            }).CheckOn(300);

    /// <summary>True if A is further from every covariance than 10 times the tolerance in each entry.</summary>
    private static bool MustRefuse(KnownFactors known, double unit, double tolerance)
    {
        if (known.Weak >= 0) return false;

        // for the x with L^T * x = 1 at the weak pivot and 0 elsewhere, x^T * A * x = Weak, and a covariance has at
        // least 0. If each entry moves by at most m, that moves by at most m * (|x_1| + |x_2| + ...)^2
        var x = new double[known.Size];
        x[known.WeakAt] = 1;
        for (var i = known.WeakAt - 1; i >= 0; i--)
        {
            for (var j = i + 1; j <= known.WeakAt; j++) x[i] -= known.L(j, i) * x[j];
        }

        var sum = x.Sum(Math.Abs);
        return -known.Weak * unit > 20 * tolerance * sum * sum;
    }
}
