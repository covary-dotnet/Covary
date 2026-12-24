using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>
/// Where the solvers of A * x = b stop answering. Every x is chosen first, and b is worked out from it without
/// rounding, in whole numbers or powers of 2.
/// </summary>
/// <remarks>
/// Not here, as it goes wrong without an error: Qr for a line far from 0, such as y = x + 5 for x near 1.7e9, and
/// Cholesky for two variables that are nearly equal and have units far apart.
/// </remarks>
public class SolverLimitTests
{
    // powers of 2 near 1e-6, 1 and 1e6, so that a change of units rounds nothing
    private static readonly double[] Units = [1.0 / (1 << 20), 1, 1 << 20];

    private static readonly string[] General = ["Lu", "BandedLu", "SparseLu"];

    [Fact]
    public void Solve_WhenRoundingCanMoveXByATenth_Refuses()
    {
        // x + g * y = 1 + g and y = 1. An epsilon in each number of the two equations moves x by up to 4 * g * epsilon
        // together, which is a tenth at g = 1 / (40 * epsilon). For a double that is between 2^46 and 2^47
        foreach (var solver in General)
        {
            foreach (var unit in Units)
            {
                AssertLimit<double>(solver, unit, 1L << 46, 1L << 47);
                AssertLimit<float>(solver, unit, 1 << 17, 1 << 18);
            }

            AssertLimit<Half>(solver, 1, 1 << 4, 1 << 5);
        }

        static void AssertLimit<T>(string solver, double unit, double inside, double outside)
            where T : System.Numerics.IFloatingPointIeee754<T>
        {
            AssertAnswer([1, 1], Solve<T>(solver, Rows(inside, unit), [(1 + inside) * unit, unit]), 0.1,
                $"{solver} of {typeof(T).Name}, g = {inside:R}, unit {unit:R}");
            AssertRefused("Rounding can change this answer by a tenth", () =>
                Solve<T>(solver, Rows(outside, unit), [(1 + outside) * unit, unit]),
                $"{solver} of {typeof(T).Name}, g = {outside:R}, unit {unit:R}");
        }

        static Matrix<double> Rows(double g, double unit) => Matrix<double>.From([[unit, g * unit], [0, unit]]);
    }

    [Fact]
    public void Solve_WhenOnlyRoundingIsLeftOfAPivot_SaysThatItIsSingular()
    {
        // [1, 1; 1, 1 + d] leaves the pivot d after taking 1 away. The 1 rounds by epsilon, and 10 times that is a
        // tenth of d at d = 100 * epsilon
        foreach (var solver in General)
        {
            foreach (var unit in Units)
            {
                AssertLimit<double>(solver, unit, Math.Pow(2, -52));
                AssertLimit<float>(solver, unit, Math.Pow(2, -23));
            }
        }

        static void AssertLimit<T>(string solver, double unit, double epsilon)
            where T : System.Numerics.IFloatingPointIeee754<T>
        {
            var (inside, outside) = (128 * epsilon, 64 * epsilon);
            AssertAnswer([1, 1], Solve<T>(solver, Rows(inside, unit), [2 * unit, (2 + inside) * unit]), 0.1,
                $"{solver} of {typeof(T).Name}, d = {inside:R}, unit {unit:R}");
            AssertRefused("Matrix is singular, to within rounding", () =>
                Solve<T>(solver, Rows(outside, unit), [2 * unit, (2 + outside) * unit]),
                $"{solver} of {typeof(T).Name}, d = {outside:R}, unit {unit:R}");
        }

        static Matrix<double> Rows(double d, double unit) =>
            Matrix<double>.From([[unit, unit], [unit, (1 + d) * unit]]);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(10)]
    [InlineData(30)]
    [InlineData(60)]
    public void Cholesky_WhenVariablesShareOneSignal_RefusesWhereATenthCanBeRounding(int n)
    {
        // variances of 1 + t and covariances of 1. The rows of A add up to n + t and those of A^-1, without signs, to
        // (2n - 2 + t) / (t * (n + t)), so the condition number is (2n - 2) / t. Times epsilon that is a tenth at
        // t = 20 * (n - 1) * epsilon
        foreach (var solver in new[] { "Cholesky", "SparseCholesky" })
        {
            foreach (var unit in Units)
            {
                AssertLimit<double>(solver, unit, Math.Pow(2, -52));
                AssertLimit<float>(solver, unit, Math.Pow(2, -23));
            }
        }

        void AssertLimit<T>(string solver, double unit, double epsilon)
            where T : System.Numerics.IFloatingPointIeee754<T>
        {
            // the sum of x is 0, so b is t * x exactly
            // SparseCholesky also adds what x misses of b, so stay a little further inside than for a dense one
            var x = Vector<double>.Create(n, i => i % 2 == 0 ? 1 : -1);
            var (inside, outside) = ((solver == "Cholesky" ? 28 : 40) * (n - 1) * epsilon, 14 * (n - 1) * epsilon);

            AssertAnswer(x, Solve<T>(solver, Rows(inside, unit), inside * unit * x), 0.1,
                $"{solver} of {typeof(T).Name}, {n} rows, t = {inside:R}, unit {unit:R}");
            AssertRefused("Matrix is not positive definite", () =>
                Solve<T>(solver, Rows(outside, unit), outside * unit * x),
                $"{solver} of {typeof(T).Name}, {n} rows, t = {outside:R}, unit {unit:R}");
        }

        Matrix<double> Rows(double t, double unit) =>
            Matrix<double>.Create(n, n, (i, j) => (i == j ? 1 + t : 1) * unit);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(200)]
    public void Qr_WhenTwoColumnsAreNearlyEqual_RefusesWhereATenthCanBeRounding(int rows)
    {
        // a column of 1s, and one of 1 and 1 + d in turn. R is root(rows / 2) * [root(2), root(2); 0, d / root(2)], and
        // its condition number is 4 / d. Times epsilon that is a tenth at d = 40 * epsilon
        foreach (var unit in Units)
        {
            AssertLimit<double>(unit, Math.Pow(2, -52));
            AssertLimit<float>(unit, Math.Pow(2, -23));
        }

        void AssertLimit<T>(double unit, double epsilon) where T : System.Numerics.IFloatingPointIeee754<T>
        {
            // only the second column gets the unit, and its x is that many times smaller
            var (inside, outside) = (64 * epsilon, 32 * epsilon);
            var x = Solve<T>("Qr", Columns(inside, unit), Vector<double>.Create(rows, i => i % 2 == 0 ? 0 : inside));

            AssertAnswer([-1, 1], [x[0], x[1] * unit], 0.1, $"{typeof(T).Name}, d = {inside:R}, unit {unit:R}");
            AssertRefused("is a linear combination of the other columns", () =>
                Solve<T>("Qr", Columns(outside, unit), new Vector<double>(rows)),
                $"{typeof(T).Name}, d = {outside:R}, unit {unit:R}");
        }

        Matrix<double> Columns(double d, double unit) => Matrix<double>.Create(rows, 2, (i, j) =>
            j == 0 ? 1 : (i % 2 == 0 ? 1 : 1 + d) * unit);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(30)]
    [InlineData(60)]
    public void Solve_WhenGivenWholeNumbers_AnswersEveryPlainProblem(int n)
    {
        // random entries from -9 to 9 with 20 more on the diagonal, and the same with a million added everywhere, which
        // costs 6 or 7 of the 16 digits. A * A^T is a covariance. None of these may be refused
        var random = new Random(n);
        for (var trial = 0; trial < Units.Length; trial++)
        {
            var a = Matrix<double>.Create(n, n, (i, j) => random.Next(-9, 10) + (i == j ? 20 : 0));
            var far = Matrix<double>.Create(n, n, (i, j) => 1e6 + a[i, j]);
            var covariance = a * a.Transpose();
            var x = Vector<double>.Create(n, _ => random.Next(-9, 10));
            x[0] = 9;

            // each trial in its own units
            var unit = Units[trial];
            var input = $"{n} rows, trial {trial}, unit {unit:R}";
            foreach (var solver in new[] { "Lu", "BandedLu", "SparseLu", "Qr" })
            {
                AssertAnswer(x, Solve<double>(solver, a * unit, a * x * unit), 1e-10, $"{solver}, {input}");
                AssertAnswer(x, Solve<double>(solver, far * unit, far * x * unit), 1e-4, $"{solver}, {input}, far");
            }

            foreach (var solver in new[] { "Cholesky", "SparseCholesky" })
            {
                AssertAnswer(
                    x, Solve<double>(solver, covariance * unit, covariance * x * unit), 1e-8, $"{solver}, {input}");
            }
        }
    }

    [Theory]
    [InlineData(3)]
    [InlineData(30)]
    [InlineData(60)]
    public void Solve_WhenARowIsMadeOfTheOthers_AlwaysRefuses(int n)
    {
        // the last row is the sum of the others. In tenths rounding hides that, and with more rows it hides more
        var random = new Random(n);
        for (var trial = 0; trial < 3; trial++)
        {
            var whole = Matrix<double>.Create(n, n, (_, _) => random.Next(-9, 10));
            for (var j = 0; j < n; j++) whole[n - 1, j] = Enumerable.Range(0, n - 1).Sum(i => whole[i, j]);

            foreach (var a in new[] { whole, whole / 10, whole / 10 * 1e6 })
            {
                var b = Vector<double>.Create(n, _ => random.Next(-9, 10));
                foreach (var solver in new[] { "Lu", "BandedLu", "SparseLu", "Qr" })
                {
                    AssertRefused("", () => Solve<double>(solver, a, b), $"{solver}, {n} rows, trial {trial}");
                }

                foreach (var solver in new[] { "Cholesky", "SparseCholesky" })
                {
                    AssertRefused("Matrix is not positive definite", () => Solve<double>(solver, a * a.Transpose(), b),
                        $"{solver}, {n} rows, trial {trial}");
                }
            }
        }
    }

    [Fact]
    public void EstimateNorm_OfWholeNumbers_IsNeverTooLargeAndSeldomBelowHalf()
    {
        // the refusals above rest on this estimate, so one that is too large would refuse right answers
        var random = new Random(1);
        var belowHalf = 0;
        for (var trial = 0; trial < 300; trial++)
        {
            var n = 2 + trial % 30;
            var m = Matrix<double>.Create(n, n, (_, _) => random.Next(-9, 10));
            var norm = Enumerable.Range(0, n).Max(j => Enumerable.Range(0, n).Sum(i => Math.Abs(m[i, j])));

            var estimate = Conditioning.EstimateNorm<double>(n, v => m * v, v => m.Transpose() * v);

            Assert.True(estimate <= norm * (1 + 1e-14), $"trial {trial}: {estimate:R} for {norm:R}");
            if (estimate < norm / 2) belowHalf++;
        }

        Assert.Equal(0, belowHalf);
    }

    private static Vector<double> Solve<T>(string solver, Matrix<double> a, Vector<double> b)
        where T : System.Numerics.IFloatingPointIeee754<T>
    {
        var n = a.Rows;
        var rows = Matrix<T>.Create(n, a.Columns, (i, j) => T.CreateChecked(a[i, j]));
        var right = Vector<T>.Create(n, i => T.CreateChecked(b[i]));
        var x = solver switch
        {
            "Lu" => Lu<T>.Factorize(rows).Solve(right),
            "BandedLu" => BandedLu<T>.Factorize(
                BandedMatrix<T>.Create(n, n - 1, n - 1, (i, j) => rows[i, j])).Solve(right),
            "SparseLu" => SparseLu<T>.Factorize(Sparse(rows)).Solve(right),
            "Qr" => Qr<T>.Factorize(rows).SolveClosest(right),
            "Cholesky" => Cholesky<T>.Factorize(rows).Solve(right),
            _ => SparseCholesky<T>.Factorize(Sparse(rows)).Solve(right),
        };

        return Vector<double>.Create(x.Length, i => double.CreateChecked(x[i]));
    }

    private static SparseMatrix<T> Sparse<T>(Matrix<T> a) where T : System.Numerics.IFloatingPointIeee754<T> =>
        SparseMatrix<T>.Create(a.Rows, a.Columns,
            from i in Enumerable.Range(0, a.Rows)
            from j in Enumerable.Range(0, a.Columns)
            where a[i, j] != T.Zero
            select (i, j, a[i, j]));

    /// <summary>Compares the largest error with the largest unknown, as the solvers do.</summary>
    private static void AssertAnswer(Vector<double> expected, Vector<double> actual, double tolerance, string input)
    {
        var error = Enumerable.Range(0, expected.Length).Max(i => Math.Abs(actual[i] - expected[i]));
        var largest = expected.ToArray().Max(Math.Abs);
        Assert.True(error < tolerance * largest, $"{input}: x is off by {error:R}, where the largest is {largest:R}");
    }

    private static void AssertRefused(string message, Action solve, string input)
    {
        var error = Record.Exception(solve);
        var refusal = error as CalculationException;
        Assert.True(refusal is not null, $"{input} was not refused, but gave {error?.ToString() ?? "x"}");
        Assert.Contains(message, refusal.Message);
    }
}
