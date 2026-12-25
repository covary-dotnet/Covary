using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The Cholesky factorisation: finds the lower triangular $L$ where $L L^T = A$, for a symmetric, positive definite
/// matrix $A$.
/// </summary>
/// <remarks>
/// Positive definite means that $x^T A x > 0$ for every $x$ except 0. A covariance is not if one of its values is
/// determined by the others, such as a temperature in Celsius and in Fahrenheit. It is refused, even if rounding hides
/// that, and <see cref="PivotedCholesky{T}"/> accepts it. Only the entries on and below the diagonal are used. Those
/// above may differ from them by rounding: up to $6 \times 10^{-6}$ of the product of the two standard deviations for a
/// double, and $5 \times 10^{-3}$ for a float. If an estimate says that this can change an answer by a tenth, it
/// throws.
/// </remarks>
public sealed class Cholesky<T> where T : IFloatingPointIeee754<T>
{
    // in columns. A matrix up to this size is one block, because whole-row operations do not pay for rows this short
    // for larger ones, anything from 4 to 64 is about as fast
    private const int BlockSize = 64;

    private readonly Matrix<T> _lower;
    private Matrix<T>? _lowerCopy;

    private Cholesky(Matrix<T> lower, T logDeterminant)
    {
        _lower = lower;
        LogDeterminant = logDeterminant;
    }

    private int Size => _lower.Rows;

    /// <summary>$L$, with zeros above the diagonal.</summary>
    /// <remarks>
    /// Every read gives the same copy, made by the first one. If you change it, the solutions stay right, but the next
    /// read gives the changed matrix.
    /// </remarks>
    public Matrix<T> Lower => _lowerCopy ??= _lower.Copy();

    /// <summary>
    /// $\log \det A$. The determinant itself can be too small or too large to store: for 400 rows of $0.1 I$ it is
    /// $10^{-400}$, which a double rounds to 0.
    /// </summary>
    public T LogDeterminant { get; }

    /// <summary>Factorises $A$ into $LL^T$, from the entries on and below its diagonal.</summary>
    /// <remarks>
    /// The limit is a condition number of $4.5 \times 10^{14}$ for a double, $8 \times 10^5$ for a float and 100 for a
    /// Half. It is that of the correlations in the 1-norm, so units do not count, but the size does: among 1000 values
    /// that are almost the same, each needs a variance of its own, such as noise, of about $4.5 \times 10^{-12}$ of the
    /// total for a double, and 0.24% for a float.
    /// </remarks>
    /// <exception cref="CalculationException">
    /// $A$ is not positive definite, or so close to singular that rounding, or what its halves differ by, can change an
    /// answer by a tenth or more.
    /// </exception>
    public static Cholesky<T> Factorize(Matrix<T> a) => Factorize(a, nameof(a));

    /// <summary>An error uses the given name for the matrix, so a caller can report its own parameter.</summary>
    internal static Cholesky<T> Factorize(Matrix<T> a, string name)
    {
        CheckSquare(a, name);
        CheckFinite(a, name);
        CheckSymmetric(a, name);

        var cholesky = FactorizeInBlocks(a, out var failedRow)
            ?? throw new CalculationException(
                $"Matrix is not positive definite (row {failedRow}), to within rounding. In a covariance, look for a " +
                "value that the others determine, such as a total or a second unit, or for a wrong entry");

        cholesky.CheckUpperHalf(a);

        return cholesky;
    }

    /// <summary>
    /// Factorises $A$, from the entries on and below its diagonal, or returns false where
    /// <see cref="Factorize(Matrix{T})"/> would say that it is not positive definite, or if an entry is NaN or
    /// infinity. If it can be factorised but is not symmetric, that is a mistake, so it still throws. A matrix that
    /// holds only rounding errors usually gives false, but throws if by chance it can be factorised.
    /// </summary>
    /// <exception cref="CalculationException">
    /// What the halves of $A$ differ by can change an answer by a tenth or more.
    /// </exception>
    public static bool TryFactorize(Matrix<T> a, [NotNullWhen(true)] out Cholesky<T>? cholesky)
    {
        CheckSquare(a, nameof(a));

        cholesky = null;
        if (!Enumerable.Range(0, a.Rows).All(i => TensorPrimitives.IsFiniteAll(a.Row(i)))) return false;

        cholesky = FactorizeInBlocks(a, out _);
        if (cholesky is null) return false;

        // check this last. If a measurement explains all of a covariance, only rounding is left, such as -5e-16 at
        // (3, 2) and -3e-16 at (2, 3). That is rarely symmetric, and the answer is nearly always false, not a mistake
        // of the caller
        CheckSymmetric(a, nameof(a));
        cholesky.CheckUpperHalf(a);

        return true;
    }

    /// <summary>
    /// Finds columns start to end - 1 of L in place, once the terms of the columns before start are subtracted, and
    /// adds their part of the log determinant. With every column at once, this is the whole algorithm. Returns the row
    /// where a is not positive definite, or -1.
    /// </summary>
    private static int FactorizeColumns(Matrix<T> lower, int start, int end, ref T logDet)
    {
        // need to find L, such that a = L * L^T. a is symmetric, so its lower half is enough
        // s          = a_{i,j} - sum_{k<j}(l_{i,k} * l_{j,k})
        // on diag    = l_{j,j} = root(s)
        // below diag = l_{i,j} = s / l_{j,j}
        // above diag = 0
        // for [4, 2; 2, 10]: root(4) = 2, 2 / 2 = 1 and root(10 - 1^2) = 3, so L = [2, 0; 1, 3]
        for (var i = start; i < lower.Rows; i++)
        {
            var rowI = lower.WritableRow(i);
            for (var j = start; j <= i && j < end; j++)
            {
                // the terms with k < start have already been subtracted
                var rowJ = lower.Row(j);
                var s = rowI[j] - TensorPrimitives.Dot(rowI[start..j], rowJ[start..j]);

                if (i == j)
                {
                    // the squares can overflow to infinity, which would make s NaN or minus infinity
                    if (!T.IsFinite(s) || s <= T.Zero) return i;

                    // the determinant of a triangular matrix is the product of its diagonal, so
                    // det(A) = det(L) * det(L^T) = product_j(l_{j,j}^2) = product_j(s), and its log is sum_j(log(s))
                    logDet += T.Log(s);
                    rowI[j] = T.Sqrt(s);
                    rowI[(j + 1)..].Clear();
                }
                else
                {
                    rowI[j] = s / rowJ[j];
                }
            }
        }

        return -1;
    }

    /// <summary>Returns null if a is not positive definite, to within rounding, with the row that shows it.</summary>
    private static Cholesky<T>? FactorizeInBlocks(Matrix<T> a, out int failedRow)
    {
        var lower = a.Copy();
        var logDet = T.Zero;
        failedRow = -1;

        // the sum for row i needs every row above it, and those of a large matrix do not fit in the processor's cache
        // so finish a block of columns, subtract their terms from every sum to the right, and go on to the next block
        for (var start = 0; start < lower.Rows; start += BlockSize)
        {
            var end = Math.Min(start + BlockSize, lower.Rows);

            failedRow = FactorizeColumns(lower, start, end, ref logDet);
            if (failedRow >= 0) return null;

            if (end < lower.Rows) SubtractBlock(lower, start, end);
        }

        // [0.07, 0.35; 0.35, 1.75] is singular, as its second row is 5 times the first. But 1.75 - 0.35^2 / 0.07 rounds
        // to 4e-16 and not to 0. About half of those with one dependent row get this far, and x is only rounding
        // an error grows from row to row, so 1e-9 can be left too, and no limit on what is left finds every one
        // rounding moves each entry of A by about epsilon of its size, and x by up to the condition number times that
        var cholesky = new Cholesky<T>(lower, logDet);
        if (Conditioning.IsTooUncertain(cholesky.ConditionNumber(a) * Rounding.MachineEpsilon<T>(), T.One))
        {
            // l_{i,i}^2 is what the rows above leave of a_{i,i}. Name the row that keeps the smallest share
            failedRow = Enumerable.Range(0, a.Rows).MinBy(i => lower[i, i] * lower[i, i] / a[i, i]);
            return null;
        }

        return cholesky;
    }

    /// <summary>
    /// Estimates how many times larger a relative error in A can be in x, once the units are taken out of both.
    /// </summary>
    private T ConditionNumber(Matrix<T> a)
    {
        // dividing a_{i,j} by root(a_{i,i} * a_{j,j}) turns a covariance into a correlation, which has no units
        // for those correlations C, it is norm(C) * norm(C^-1), where the norm is the largest sum of magnitudes in a
        // column. [1, 0.99; 0.99, 1] gives 1.99 * 100 = 199, so x loses about 2 digits
        var deviations = Vector<T>.Create(Size, i => T.Sqrt(a[i, i]));
        var correlations = Matrix<T>.CreateSymmetric(Size, (i, j) => a[i, j] / (deviations[i] * deviations[j]));
        var largest = T.Zero;
        for (var i = 0; i < Size; i++)
        {
            largest = T.Max(largest, TensorPrimitives.SumOfMagnitudes(correlations.Row(i)));
        }

        // C * x = v is A * (x / deviations) = v * deviations. C is symmetric, so C^-1 is its own transpose
        Vector<T> SolveC(Vector<T> v) => Solve(v.PointwiseMultiply(deviations)).PointwiseMultiply(deviations);

        return largest * T.CreateChecked(Conditioning.EstimateNorm<T>(Size, SolveC, SolveC));
    }

    /// <summary>Throws if the entries above the diagonal, which were not used, can change x by a tenth.</summary>
    private void CheckUpperHalf(Matrix<T> a)
    {
        if (HasEqualHalves(a)) return;

        // let U hold how much more each entry above the diagonal is than the one below it, so L * L^T = A - U
        // if A * y = b, but (A - U) * x = b was solved, then (A - U) * (x - y) = U * y, so x - y = (A - U)^-1 * U * y
        // the norm of (A - U)^-1 * U is the most that x can be off, as a share of y
        // for [1, 0.999999; 0.999995, 1], U has 4e-6 and the entries of the inverse are near 1e5, so that is 0.8
        var u = Matrix<T>.Create(Size, Size, (i, j) => j > i ? a[i, j] - a[j, i] : T.Zero);

        // as in ConditionNumber, x / deviations has no units
        var deviations = Vector<T>.Create(Size, i => T.Sqrt(a[i, i]));
        var inverses = Vector<T>.Create(Size, i => T.One / deviations[i]);
        var transpose = u.Transpose();

        var change = Conditioning.EstimateNorm<T>(
            Size,
            v => Solve(u * v.PointwiseMultiply(inverses)).PointwiseMultiply(deviations),
            v => (transpose * Solve(v.PointwiseMultiply(deviations))).PointwiseMultiply(inverses));

        if (Conditioning.IsTooUncertain(change, 1.0))
            throw new CalculationException(
                "Matrix is so close to singular that the small difference between its two halves can change an " +
                "answer by a tenth or more. Work it out with fewer rounding errors, or look for a value that the " +
                "others determine");
    }

    private static bool HasEqualHalves(Matrix<T> a)
    {
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j < i; j++)
            {
                if (a[i, j] != a[j, i]) return false;
            }
        }

        return true;
    }

    /// <summary>Subtracts the terms of a finished block of columns from every sum to the right.</summary>
    private static void SubtractBlock(Matrix<T> lower, int start, int end)
    {
        // each column of the block, stored as a row, so that it can be subtracted from a whole row at once
        var columns = Matrix<T>.Create(end - start, lower.Rows - end, (k, j) => lower[end + j, start + k]);

        for (var i = end; i < lower.Rows; i++)
        {
            // a_{i,j} -= l_{i,k} * l_{j,k}, for every j from end to i
            var rest = lower.WritableRow(i)[end..(i + 1)];
            for (var k = start; k < end; k++)
            {
                Entries.MultiplyAdd(columns.Row(k - start)[..rest.Length], -lower[i, k], rest, rest);
            }
        }
    }

    /// <summary>Finds $z$ where $Lz = b$.</summary>
    public Vector<T> SolveLower(ReadOnlySpan<T> b)
    {
        if (b.Length != Size) throw new ArgumentException($"Expected {Size} values, but got {b.Length}", nameof(b));
        CheckFinite(b, nameof(b));

        // z_i = (b_i - sum_{k<i}(L_{i,k} * z_k)) / L_{i,i}
        var z = new Vector<T>(Size);

        // top to bottom: row i only needs the z values above it
        for (var i = 0; i < Size; i++)
        {
            var row = _lower.Row(i);
            z[i] = (b[i] - TensorPrimitives.Dot(row[..i], z.AsSpan()[..i])) / row[i];
        }

        return z;
    }

    /// <summary>Finds $Z$ where $LZ = B$, with one right-hand side in each column of $B$.</summary>
    public Matrix<T> SolveLower(Matrix<T> b)
    {
        CheckRightHandSides(b, Size, nameof(b));

        // the same steps as for one vector, but on whole rows, so every column is solved together:
        // z_i = (b_i - sum_{k<i}(L_{i,k} * z_k)) / L_{i,i}
        var z = new Matrix<T>(Size, b.Columns);

        for (var i = 0; i < Size; i++)
        {
            var row = z.WritableRow(i);
            b.Row(i).CopyTo(row);

            for (var k = 0; k < i; k++)
            {
                Entries.MultiplyAdd(z.Row(k), -_lower[i, k], row, row);
            }

            Entries.Divide(row, _lower[i, i], row);
        }

        return z;
    }

    /// <summary>Finds $x$ where $Ax = b$, for the matrix $A$ that was factorised.</summary>
    /// <remarks>
    /// Factorize judges the error in units of the standard deviations. If those are far apart, an unknown that belongs
    /// to a small one can be off by more than a tenth of the largest, and this does not say so. Lu does.
    /// </remarks>
    public Vector<T> Solve(ReadOnlySpan<T> b)
    {
        // A = L * L^T, so solve Lz = b, then L^T x = z
        var z = SolveLower(b);

        // x_i = (z_i - sum_{k>i}(L_{k,i} * x_k)) / L_{i,i}
        // x takes the place of z, one value at a time
        var x = z.AsWritableSpan();

        // bottom to top: as soon as x_i is known, subtract its term from every sum above it
        for (var i = Size - 1; i >= 0; i--)
        {
            var row = _lower.Row(i);
            x[i] /= row[i];
            Entries.MultiplyAdd(row[..i], -x[i], x[..i], x[..i]);
        }

        return z;
    }

    /// <summary>Finds $X$ where $AX = B$, with one right-hand side in each column of $B$.</summary>
    /// <remarks>
    /// It takes as long as one call for each column. For $B = I$ it gives the inverse of $A$, but <see cref="Inverse"/>
    /// is faster.
    /// </remarks>
    public Matrix<T> Solve(Matrix<T> b)
    {
        CheckRightHandSides(b, Size, nameof(b));

        // L is stored by rows, and one column at a time already reads it in that order. Whole rows, as in SolveLower,
        // only pay for many columns
        return b.MapColumns(Size, column => Solve(column));
    }

    /// <summary>Finds the inverse of $A$, for the matrix $A$ that was factorised.</summary>
    /// <remarks>It is rarely needed: to find $x$ where $Ax = b$, <c>Solve(b)</c> is faster and more accurate.</remarks>
    public Matrix<T> Inverse()
    {
        // A = L * L^T, so A^-1 = W^T * W, where W = L^-1
        var w = InverseLower();
        var inverse = new Matrix<T>(Size, Size);

        // inverse_{i,j} = sum_{k>=i}(w_{k,i} * w_{k,j}), for j <= i
        // k is the outer loop, so each step adds a multiple of one row of W
        for (var k = 0; k < Size; k++)
        {
            for (var i = 0; i <= k; i++)
            {
                var row = inverse.WritableRow(i)[..(i + 1)];
                Entries.MultiplyAdd(w.Row(k)[..(i + 1)], w[k, i], row, row);
            }
        }

        // the inverse is symmetric, so copy the lower half to the upper half
        for (var i = 0; i < Size; i++)
        {
            for (var j = 0; j < i; j++)
            {
                inverse[j, i] = inverse[i, j];
            }
        }

        return inverse;
    }

    /// <summary>Finds W where LW = I. W is lower triangular too.</summary>
    internal Matrix<T> InverseLower()
    {
        var w = new Matrix<T>(Size, Size);

        // using whole rows of W, where e_i is row i of the identity:
        // w_i = (e_i - sum_{k<i}(L_{i,k} * w_k)) / L_{i,i}
        for (var i = 0; i < Size; i++)
        {
            var row = w.WritableRow(i)[..(i + 1)];
            row[i] = T.One;

            for (var k = 0; k < i; k++)
            {
                // w_k is 0 past column k
                var target = row[..(k + 1)];
                Entries.MultiplyAdd(w.Row(k)[..(k + 1)], -_lower[i, k], target, target);
            }

            Entries.Divide(row, _lower[i, i], row);
        }

        return w;
    }
}
