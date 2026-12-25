using System.Numerics;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

/// <summary>A square matrix that is hard to factorise without losing digits.</summary>
/// <param name="NearlySingular">
/// True if rounding may leave A * x = b without an answer, so that a CalculationException is as good as an answer.
/// </param>
internal sealed record HardMatrix<T>(string Name, Matrix<T> A, bool NearlySingular = false) where T : INumberBase<T>
{
    public override string ToString() => Name;
}

/// <summary>The matrices that every factorisation is tested on. FactorizationTests has the rules.</summary>
internal static class HardMatrices
{
    private static readonly int[] Sizes = [1, 2, 3, 10, 70];

    public static IEnumerable<HardMatrix<T>> All<T>() where T : IFloatingPointIeee754<T>, IMinMaxValue<T> =>
        AtEveryScale<T>(General<T>).Concat(Covariances<T>());

    /// <summary>Those that are symmetric and positive definite, or semidefinite if they are nearly singular.</summary>
    public static IEnumerable<HardMatrix<T>> Covariances<T>() where T : IFloatingPointIeee754<T>, IMinMaxValue<T> =>
        AtEveryScale<T>(Covariances<T>);

    /// <summary>Covariances where one variable is made from the others. Rounding often hides that.</summary>
    public static IEnumerable<HardMatrix<T>> Singular<T>() where T : IFloatingPointIeee754<T>, IMinMaxValue<T> =>
        AtEveryScale<T>(Singular<T>);

    /// <summary>Q * D * Q^T, with eigenvalues from 1 down to 1 / condition, evenly spread by their logs.</summary>
    public static Matrix<double> CovarianceWithCondition(double condition, int size, Random random)
    {
        var q = SymmetricEigen<double>.Factorize(
            Matrix<double>.CreateSymmetric(size, (_, _) => random.NextDouble() - 0.5)).Vectors;
        double Value(int k) => Math.Pow(condition, -k / (size - 1.0));

        return Matrix<double>.CreateSymmetric(
            size, (i, j) => Enumerable.Range(0, size).Sum(k => q[i, k] * Value(k) * q[j, k]));
    }

    /// <summary>
    /// The inverse, one column at a time, so rounding makes its two halves differ. It is not refined, because then they
    /// would hardly differ, and inverses from elsewhere do.
    /// </summary>
    public static Matrix<double> InverseByLu(Matrix<double> a) =>
        Matrix<double>.Identity(a.Rows).MapColumns(a.Rows, Lu<double>.Factorize(a).SolveUnchecked);

    private static IEnumerable<HardMatrix<double>> General<T>(int n) where T : IFloatingPointIeee754<T>
    {
        var a = RandomEntries(n);
        var units = Units<T>(n);

        yield return new("random", a);

        // elimination that does not swap rows divides by the diagonal, and makes the rounding about 1000 times larger
        yield return new("small diagonal", Matrix<double>.Create(n, n, (i, j) => a[i, j] * (i == j ? 1e-3 : 1)));
        yield return new("badly scaled rows", Matrix<double>.Create(n, n, (i, j) => a[i, j] * units[i]));

        // as in [1, 1e8; 1, 1]: the 1 in the first row is a poor pivot, because it is tiny next to the rest of its row
        var large = units[^1] / units[0];
        yield return new("one large row", Matrix<double>.Create(n, n, (i, j) => (i, j) switch
        {
            (0, 0) => 1,
            (0, _) => a[i, j] * large,
            _ => a[i, j]
        }));
    }

    private static IEnumerable<HardMatrix<double>> Covariances<T>(int n) where T : IFloatingPointIeee754<T>
    {
        // B * B^T is the covariance of B * z, where z holds independent standard normals
        var b = RandomEntries(n);
        var a = b * b.Transpose() + Matrix<double>.Identity(n);
        var units = Units<T>(n);

        yield return new("covariance", a);
        yield return new("mixed units", Matrix<double>.Create(n, n, (i, j) => a[i, j] * (units[i] * units[j])));
        yield return new("Hilbert", Matrix<double>.Create(n, n, (i, j) => 1.0 / (i + j + 1)), NearlySingular: true);

        // copies of one signal, each with a little noise of its own. Digits are left, so refusing it is wrong
        var noise = units[0] * units[0];
        yield return new("correlated", Matrix<double>.Create(n, n, (i, j) => i == j ? 1 + noise : 1));

        // the last variable is the first one plus a millionth of its own
        var copy = Matrix<double>.Create(n, n, (i, j) => i < n - 1 ? b[i, j] : b[0, j] + 1e-6 * b[i, j]);
        yield return new("nearly dependent", copy * copy.Transpose(), NearlySingular: true);

        // n variables that are made from n / 2. For n = 1 that leaves a 0
        var half = Matrix<double>.Create(n, n / 2, (i, j) => b[i, j]);
        yield return new("low rank", half * half.Transpose(), NearlySingular: true);
    }

    private static IEnumerable<HardMatrix<double>> Singular<T>(int n) where T : IFloatingPointIeee754<T>
    {
        if (n < 2) yield break;

        // one row for each variable
        var b = RandomEntries(n);
        var units = Units<T>(n);

        var copy = WithLastRow(j => b[0, j]);
        yield return new("copy", copy, NearlySingular: true);
        yield return new("copy in mixed units", Matrix<double>.Create(n, n, (i, j) =>
            copy[i, j] * (units[i] * units[j])), NearlySingular: true);
        yield return new("total", WithLastRow(j => Enumerable.Range(0, n - 1).Sum(i => b[i, j])), NearlySingular: true);

        // a small difference in a small unit. It magnifies the rounding of the two, so more than 1e-16 can be left
        if (n > 2)
        {
            for (var j = 0; j < n; j++) b[1, j] = b[0, j] + b[1, j] / 100;
            yield return new("difference", WithLastRow(j => 100 * (b[1, j] - b[0, j])), NearlySingular: true);
        }

        Matrix<double> WithLastRow(Func<int, double> last)
        {
            var rows = Matrix<double>.Create(n, n, (i, j) => i < n - 1 ? b[i, j] : last(j));
            return rows * rows.Transpose();
        }
    }

    private static IEnumerable<HardMatrix<T>> AtEveryScale<T>(Func<int, IEnumerable<HardMatrix<double>>> matrices)
        where T : IFloatingPointIeee754<T>, IMinMaxValue<T>
    {
        // the square of the first is too large to store, and that of the second loses digits
        var huge = 10 * Math.Sqrt(double.CreateChecked(T.MaxValue));

        return
            from scale in new[] { 1, huge, 1 / huge }
            from n in Sizes
            where n < 70 || scale == 1 // the largest take most of the time
            from matrix in matrices(n)
            select new HardMatrix<T>(
                $"{matrix.Name}, {n} rows, times {scale:G2}",
                Matrix<T>.Create(n, n, (i, j) => T.CreateChecked(matrix.A[i, j] * scale)),
                matrix.NearlySingular);
    }

    private static Matrix<double> RandomEntries(int n)
    {
        var random = new Random(1);

        return Matrix<double>.Create(n, n, (_, _) => random.NextDouble() - 0.5);
    }

    /// <summary>A unit for each row, going up from 1e-4 to 1e4 for a double, and from 0.02 to 50 for a float.</summary>
    private static double[] Units<T>(int n) where T : IFloatingPointIeee754<T>
    {
        // the largest divided by the smallest is 1 / root(epsilon), which is half of the digits
        var smallest = Math.Pow(double.CreateChecked(T.BitIncrement(T.One) - T.One), 0.25);

        return Enumerable.Range(0, n).Select(i => Math.Pow(smallest, 1 - 2.0 * i / Math.Max(n - 1, 1))).ToArray();
    }
}
