using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>The checks a method makes on a matrix it is given. The name is that of its own parameter.</summary>
internal static class MatrixChecks
{
    private const string PassTheMean = ". If they should be equal, pass the mean of the matrix and its transpose";

    /// <summary>Checks that T has fractions. In whole numbers 1 / 2 is 0, which would give wrong answers.</summary>
    public static void CheckCanDivide<T>(Matrix<T> matrix, string name) where T : INumberBase<T>
    {
        if (T.One is not (double or float or Half or Complex))
            throw new ArgumentException(
                $"Use a matrix of double, float, Half or Complex, and not of {typeof(T).Name}", name);
    }

    public static void CheckSquare<T>(Matrix<T> matrix, string name) where T : INumberBase<T>
    {
        if (matrix.Rows != matrix.Columns)
            throw new ArgumentException($"Matrix must be square, but is {matrix.Rows} by {matrix.Columns}", name);
    }

    public static void CheckSquare<T>(SparseMatrix<T> matrix, string name) where T : INumberBase<T>
    {
        if (matrix.Rows != matrix.Columns)
            throw new ArgumentException($"Matrix must be square, but is {matrix.Rows} by {matrix.Columns}", name);
    }

    public static void CheckSquare<T>(Matrix<T> matrix, int size, string name) where T : INumberBase<T>
    {
        if (matrix.Rows != size || matrix.Columns != size)
            throw new ArgumentException(
                $"Expected a {size} by {size} matrix, but got {matrix.Rows} by {matrix.Columns}", name);
    }

    public static void CheckFinite<T>(Matrix<T> matrix, string name) where T : INumberBase<T>
    {
        for (var i = 0; i < matrix.Rows; i++)
        {
            for (var j = 0; j < matrix.Columns; j++)
            {
                if (!T.IsFinite(matrix[i, j]))
                    throw new ArgumentException($"Entry ({i}, {j}) is {matrix[i, j]}, but must be finite", name);
            }
        }
    }

    public static void CheckFinite<T>(BandedMatrix<T> matrix, string name) where T : INumberBase<T>
    {
        for (var i = 0; i < matrix.Rows; i++)
        {
            for (var j = matrix.FirstColumn(i); j <= matrix.LastColumn(i); j++)
            {
                if (!T.IsFinite(matrix[i, j]))
                    throw new ArgumentException($"Entry ({i}, {j}) is {matrix[i, j]}, but must be finite", name);
            }
        }
    }

    public static void CheckFinite<T>(SparseMatrix<T> matrix, string name) where T : INumberBase<T>
    {
        foreach (var (row, column, value) in matrix.Entries)
        {
            if (!T.IsFinite(value))
                throw new ArgumentException($"Entry ({row}, {column}) is {value}, but must be finite", name);
        }
    }

    /// <summary>Checks a matrix with one right-hand side in each column, for a system with this many rows.</summary>
    public static void CheckRightHandSides<T>(Matrix<T> b, int rows, string name) where T : INumberBase<T>
    {
        if (b.Rows != rows) throw new ArgumentException($"Expected {rows} rows, but got {b.Rows}", name);
        CheckFinite(b, name);
    }

    /// <summary>
    /// Allows (i, j) and (j, i) to differ by rounding, or by rounding(i, j) if the caller knows a larger error. Use one
    /// of the two for both after this. The matrix must be square and finite.
    /// </summary>
    public static void CheckSymmetric<T>(Matrix<T> matrix, string name, Func<int, int, T>? rounding = null)
        where T : IFloatingPointIeee754<T>
    {
        CheckHalves(matrix, name, (i, j) => T.Max(
            UsualRounding(matrix[i, i], matrix[j, j]), rounding is null ? T.Zero : rounding(i, j)));
    }

    /// <summary>
    /// Allows (i, j) and (j, i) to differ by the tolerance of the caller, and by the last digits of the largest entry.
    /// The matrix must be square and finite.
    /// </summary>
    public static void CheckSymmetricWithin<T>(Matrix<T> matrix, T tolerance, string name)
        where T : IFloatingPointIeee754<T>
    {
        // F * P * F^T is only symmetric to a few epsilon, and the tolerance can be 0
        var rounding = T.CreateChecked(10) * Rounding.MachineEpsilon<T>() * matrix.LargestMagnitude;
        CheckHalves(matrix, name, (_, _) => T.Max(tolerance, rounding), PassTheMean);
    }

    /// <summary>
    /// The mean of a square, finite matrix and its transpose, for a type that says so in its summary. They may only
    /// differ by the rounding of an inverse, or by rounding(i, j) if the caller knows a larger error.
    /// </summary>
    public static Matrix<double> MeanOfHalves(
        Matrix<double> matrix, string name, Func<int, int, double>? rounding = null)
    {
        CheckSquare(matrix, name);
        CheckFinite(matrix, name);

        // A^-1 loses as many digits as the condition number has. Allow half of the 16: 1.5e-8 of the deviations
        var share = Math.Sqrt(Rounding.MachineEpsilon<double>());
        CheckHalves(
            matrix,
            name,
            (i, j) => Math.Max(
                share * Math.Sqrt(Math.Abs(matrix[i, i])) * Math.Sqrt(Math.Abs(matrix[j, j])),
                rounding?.Invoke(i, j) ?? 0),
            PassTheMean);

        return MatrixOperations.Symmetric(matrix);
    }

    private static void CheckHalves<T>(
        Matrix<T> matrix, string name, Func<int, int, T> allowed, string advice = "")
        where T : IFloatingPointIeee754<T>
    {
        for (var i = 0; i < matrix.Rows; i++)
        {
            for (var j = 0; j < i; j++)
            {
                var difference = T.Abs(matrix[i, j] - matrix[j, i]);
                if (difference != T.Zero && difference > allowed(i, j))
                    throw new ArgumentException(
                        $"Matrix is not symmetric: entry ({i}, {j}) is {matrix[i, j]}, " +
                        $"but ({j}, {i}) is {matrix[j, i]}{advice}", name);
            }
        }
    }

    /// <summary>
    /// Allows (i, j) and (j, i) to differ by rounding. Use one of the two for both after this. The matrix must be
    /// square and finite.
    /// </summary>
    public static void CheckSymmetric<T>(SparseMatrix<T> matrix, string name) where T : IFloatingPointIeee754<T>
    {
        foreach (var (row, column, value) in matrix.Entries)
        {
            var opposite = matrix[column, row];
            if (value == opposite) continue;

            if (T.Abs(value - opposite) > UsualRounding(matrix[row, row], matrix[column, column]))
                throw new ArgumentException(
                    $"Matrix is not symmetric: entry ({row}, {column}) is {value}, but ({column}, {row}) is " +
                    $"{opposite}. Store both halves", name);
        }
    }

    /// <summary>
    /// CheckSymmetric for a matrix that need not be a covariance, so that small entries on the diagonal do not make
    /// it strict. (i, j) and (j, i) may also differ by the rounding of the largest entry.
    /// </summary>
    public static void CheckSymmetricToTheLargest<T>(Matrix<T> matrix, string name) where T : IFloatingPointIeee754<T>
    {
        // an entry can be 0 apart from rounding, on the diagonal too. 5000 allows 1e-12 of the largest for a double
        var tolerance = T.CreateChecked(5000) * Rounding.MachineEpsilon<T>() * matrix.LargestMagnitude;
        CheckSymmetric(matrix, name, (_, _) => tolerance);
    }

    /// <summary>
    /// Allows (i, j) and the conjugate of (j, i) to differ by rounding. Use one of the two for both after this. The
    /// matrix must be square and finite.
    /// </summary>
    public static void CheckHermitian(Matrix<Complex> matrix, string name)
    {
        // an entry can be 0 apart from rounding, on the diagonal too. That is up to about 1e-12 of the largest, which
        // SymmetricEigen allows as well
        var largest = Enumerable.Range(0, matrix.Rows)
            .Select(i => matrix.Row(i).ToArray().Max(entry => entry.Magnitude))
            .DefaultIfEmpty()
            .Max();

        for (var i = 0; i < matrix.Rows; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var (entry, opposite) = (matrix[i, j], matrix[j, i]);
                var usual = UsualRounding(matrix[i, i].Real, matrix[j, j].Real);
                if ((entry - Complex.Conjugate(opposite)).Magnitude <= Math.Max(usual, 1e-12 * largest)) continue;

                throw new ArgumentException(
                    $"Matrix is not Hermitian: entry ({i}, {j}) is {entry}, " + (i == j
                        ? "but the diagonal must be real"
                        : $"but ({j}, {i}) is {opposite}, and not its conjugate"), name);
            }
        }
    }

    /// <summary>How far (i, j) may be from its mirror image, from the entries (i, i) and (j, j).</summary>
    private static T UsualRounding<T>(T ii, T jj) where T : IFloatingPointIeee754<T>
    {
        // X^T * X differs in the last digit at most, but A^-1 or A - B can lose 10 digits and still be a useful
        // covariance. A mistake, such as a wrong sign or a half that was never filled in, shows in the first digits
        // so ask for a third of them: 6e-6 for a double, and 5e-3 for a float
        var share = T.Cbrt(Rounding.MachineEpsilon<T>());

        // the covariance of i and j is at most root(a_{i,i} * a_{j,j}), whatever their units are
        return share * (T.Sqrt(T.Abs(ii)) * T.Sqrt(T.Abs(jj)));
    }
}
