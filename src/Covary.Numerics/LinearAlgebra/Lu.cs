using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.LinearAlgebra.NumberSize;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Splits a square matrix $A$ into a lower triangular $L$ times an upper triangular $U$, to solve $Ax = b$ and find the
/// determinant.
/// </summary>
/// <remarks>
/// This is Gaussian elimination, the way to solve simultaneous equations by hand. For $2x + y = 5$ and $x + 3y = 10$,
/// taking half of the first from the second leaves $2.5y = 7.5$. So $y = 3$, and then $2x + 3 = 5$ gives $x = 1$. In
/// matrices, $A = \begin{pmatrix} 2 &amp; 1 \\ 1 &amp; 3 \end{pmatrix}$ became
/// $U = \begin{pmatrix} 2 &amp; 1 \\ 0 &amp; 2.5 \end{pmatrix}$, and
/// $L = \begin{pmatrix} 1 &amp; 0 \\ 0.5 &amp; 1 \end{pmatrix}$ holds the half, so $LU = A$.
/// <para>
/// For a covariance use <see cref="Cholesky{T}"/>, for a banded matrix <see cref="BandedLu{T}"/>, and for more rows
/// than columns <see cref="Qr{T}"/>. For a large sparse matrix use <see cref="SparseCholesky{T}"/> if it is symmetric
/// and positive definite, and <see cref="SparseLu{T}"/> if not. If their factors would fill up, as for a grid in three
/// dimensions, use <see cref="ConjugateGradient{T}"/> and <see cref="Gmres{T}"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">double, float, Half or Complex.</typeparam>
public sealed class Lu<T> where T : INumberBase<T>
{
    // both share one matrix: before the diagonal is L, without its 1s, and the rest is U
    private readonly Matrix<T> _lu;

    // the rows stay where they were in A, and this lists them in the order they were used
    private readonly int[] _order;

    // a copy, so that Solve can put its answer back into the equations
    private readonly Matrix<T> _a;

    private Lu(Matrix<T> a, Matrix<T> lu, int[] order, T determinant, bool isSingular)
    {
        _lu = lu;
        _order = order;
        _a = a.Copy();
        Determinant = determinant;
        IsSingular = isSingular;
    }

    /// <summary>
    /// The determinant: how many times larger $A$ makes an area, or a volume for three rows. It is negative if $A$ also
    /// reflects shapes, like a mirror, and 0 if $A$ squashes them flat. For complex numbers it is complex too.
    /// </summary>
    /// <remarks>
    /// $\begin{pmatrix} 3 &amp; 0 \\ 0 &amp; 2 \end{pmatrix}$ turns a 1 by 1 square into a 3 by 2 rectangle, so its
    /// determinant is 6. It is a product, so if it becomes too large to store on the way, the result is infinity, and
    /// if too small, 0. For a singular matrix it should be 0, but rounding can leave about $10^{-16}$. IsSingular
    /// allows for that.
    /// </remarks>
    public T Determinant { get; }

    /// <summary>
    /// True if the rows of $A$ are linearly dependent, to within rounding: one is a combination of the others. $Ax = b$
    /// then has no solution or infinitely many, so Solve throws.
    /// </summary>
    /// <remarks>
    /// A small determinant does not mean this: $0.1 I$ with 400 rows has a determinant of $10^{-400}$, but is easy to
    /// solve. Rounding can hide a singular matrix, and can make a matrix that is very close to singular count as one: a
    /// pivot under 100 epsilon of what elimination took from it counts as 0, which is $2.2 \times 10^{-14}$ for a
    /// double.
    /// </remarks>
    public bool IsSingular { get; }

    /// <summary>
    /// Splits $A$ into $LU$, with its rows in the order they were used. Unlike Cholesky and Qr, it accepts a singular
    /// matrix, because that still has a determinant.
    /// </summary>
    public static Lu<T> Factorize(Matrix<T> a)
    {
        CheckCanDivide(a, nameof(a));
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));

        var n = a.Rows;
        var lu = a.Copy();
        var order = Enumerable.Range(0, n).ToArray();
        var determinant = T.One;
        var isSingular = false;

        // for each unknown k, swap the best row for removing it into place k, then take multiples of that row from
        // the ones below. Entry k of the chosen row is the pivot, and choosing the largest is partial pivoting
        for (var k = 0; k < n; k++)
        {
            var best = FindPivot(lu, order, k);
            if (best != k)
            {
                // swapping two rows sends (x, y) to (y, x). That is a reflection, so the sign changes
                (order[k], order[best]) = (order[best], order[k]);
                determinant = -determinant;
            }

            // if even the best is 0, unknown k is already gone from every row that is left, so no pivot can be found
            if (lu[order[k], k] == T.Zero) return new Lu<T>(a, lu, order, T.Zero, isSingular: true);
            isSingular |= IsRoundingError(lu, order, k);

            for (var i = k + 1; i < n; i++)
            {
                Eliminate(lu, order[k], order[i], k);
            }

            // elimination is a shear, which keeps every area, so det(A) is the product of the pivots, up to the sign
            determinant *= lu[order[k], k];
        }

        return new Lu<T>(a, lu, order, determinant, isSingular);
    }

    /// <summary>Finds $x$ where $Ax = b$, for the matrix $A$ that was factorised.</summary>
    /// <remarks>
    /// $x$ is right to about the last digit of its largest entry, for the numbers as they are stored. But storing a
    /// number rounds it, and that alone can move the $x$ of a badly conditioned $A$ much further.
    /// <para>
    /// The error of that rounding is compared with the largest unknown. So a small one beside a huge one, or one that
    /// depends only on others near 0, can be all rounding error, and Solve does not say so. If the unknowns have
    /// different units, use units that make them about equally large.
    /// </para>
    /// </remarks>
    /// <exception cref="CalculationException">
    /// $A$ is singular, or rounding can change an unknown by a tenth of the largest one or more.
    /// </exception>
    public Vector<T> Solve(ReadOnlySpan<T> b)
    {
        var rightSide = Vector<T>.From(b);
        var x = Refine(SolveUnchecked(rightSide), rightSide);

        var error = Conditioning.LargestError(_a, x, rightSide, Substitute, SubstituteTransposed);
        if (Conditioning.IsTooUncertain(error, LargestMagnitude(x)))
            throw new CalculationException(Conditioning.TooUncertain);

        return x;
    }

    /// <summary>
    /// Finds $X$ where $AX = B$, with one right-hand side in each column of $B$. It throws if any of them would alone.
    /// </summary>
    /// <remarks>
    /// It takes as long as one call for each column. For $B = I$ it gives the inverse of $A$, which is rarely needed:
    /// to find $x$, <c>Solve(b)</c> is faster and more accurate.
    /// </remarks>
    public Matrix<T> Solve(Matrix<T> b)
    {
        CheckRightHandSides(b, _order.Length, nameof(b));

        // L and U are stored by rows, and one column at a time already reads them in that order
        return b.MapColumns(b.Rows, column => Solve(column));
    }

    /// <summary>
    /// Solve, but it does not correct x, or ask how far rounding can move it. It is for a caller that measures its own
    /// error, and still throws if A is singular.
    /// </summary>
    internal Vector<T> SolveUnchecked(Vector<T> b)
    {
        var n = _order.Length;
        if (b.Length != n) throw new ArgumentException($"Expected {n} values, but got {b.Length}", nameof(b));
        CheckFinite(b.AsSpan(), nameof(b));
        if (IsSingular)
            throw new CalculationException(Conditioning.Singular);

        return Substitute(b);
    }

    /// <summary>
    /// Iterative refinement: solves again for what x misses, b - A * x, and adds that, until the last digit is right.
    /// </summary>
    private Vector<T> Refine(Vector<T> x, Vector<T> b)
    {
        // for x = 0 and 3x + y = 7, the second equation has the larger pivot, so x = (7 - y) / 3. That leaves about
        // 3e-16, the rounding error of a 7, although the first equation says exactly 0. One step finds the 0
        //
        // rounding is about as large a share of each step as it was of the first x. If that is 1e-6, the steps are
        // 1e-6, 1e-12 and 1e-18 of x, so two of them say how large the next will be. Stop when that is lost in the
        // last digit of x, which takes one step up to a condition number of about 1e8 for a double
        var limit = Rounding.MachineEpsilonAsDouble<T>() / 10;
        var last = LargestMagnitude(x);

        // Solve refuses an x where that share is above 0.1, so 20 are plenty
        for (var step = 0; step < 20; step++)
        {
            var move = Substitute(Missing(_a, x, b));
            var size = LargestMagnitude(move);

            // if the steps do not shrink, rounding is most of each, and more of them would only take time
            if (step > 0 && !(size <= last / 2)) return x;

            // NaN ends it too, and then Solve refuses x
            x += move;
            if (!(size / last * size > limit * LargestMagnitude(x))) return x;
            last = size;
        }

        return x;
    }

    /// <summary>b - A * x in twice the digits, because almost all of them cancel.</summary>
    private static Vector<T> Missing(Matrix<T> a, Vector<T> x, Vector<T> b)
    {
        // these are all the types that Factorize accepts
        object missing = (a, -x, b) switch
        {
            (Matrix<double> m, Vector<double> y, Vector<double> c) => MissingReal(m, y, c),
            (Matrix<float> m, Vector<float> y, Vector<float> c) => MissingReal(m, y, c),
            (Matrix<Half> m, Vector<Half> y, Vector<Half> c) => MissingReal(m, y, c),
            (Matrix<Complex> m, Vector<Complex> y, Vector<Complex> c) => MissingComplex(m, y, c),
            _ => throw new NotSupportedException($"Lu has no refinement for {typeof(T).Name}"),
        };

        return (Vector<T>)missing;
    }

    /// <summary>b + A * y, where y is -x.</summary>
    private static Vector<TReal> MissingReal<TReal>(Matrix<TReal> a, Vector<TReal> y, Vector<TReal> b)
        where TReal : IFloatingPointIeee754<TReal> => Vector<TReal>.Create(b.Length, i =>
    {
        var (sum, lost) = Rounding.AddProducts(b[i], TReal.Zero, a.Row(i), y.AsSpan());
        return sum + lost;
    });

    /// <summary>b + A * y, where y is -x.</summary>
    private static Vector<Complex> MissingComplex(Matrix<Complex> a, Vector<Complex> y, Vector<Complex> b)
    {
        // a complex number is stored as its two parts, so a row is p, q, p, q and so on
        // (p + qi)(u + vi) = (pu - qv) + (pv + qu)i, so the real part needs u, -v and the imaginary part v, u
        var (forReal, forImaginary) = (new double[2 * y.Length], new double[2 * y.Length]);
        for (var j = 0; j < y.Length; j++)
        {
            (forReal[2 * j], forReal[2 * j + 1]) = (y[j].Real, -y[j].Imaginary);
            (forImaginary[2 * j], forImaginary[2 * j + 1]) = (y[j].Imaginary, y[j].Real);
        }

        return Vector<Complex>.Create(b.Length, i =>
        {
            var row = MemoryMarshal.Cast<Complex, double>(a.Row(i));
            var real = Rounding.AddProducts(b[i].Real, 0, row, forReal);
            var imaginary = Rounding.AddProducts(b[i].Imaginary, 0, row, forImaginary);
            return new Complex(real.Sum + real.Lost, imaginary.Sum + imaginary.Lost);
        });
    }

    private Vector<T> Substitute(Vector<T> b)
    {
        // L * U is A with its rows in the order they were used, so take b in that order too
        // now L * (U * x) = b, so first solve L * y = b (forward substitution)
        // y_i = b_i - sum_{k<i}(L_{i,k} * y_k)
        var y = new Vector<T>(b.Length);
        for (var i = 0; i < y.Length; i++)
        {
            var row = _lu.Row(_order[i]);
            y[i] = b[_order[i]] - TensorPrimitives.Dot(row[..i], y.AsSpan()[..i]);
        }

        // then U * x = y (back substitution), from the bottom up, because the last equation has only one unknown
        // x_i = (y_i - sum_{k>i}(U_{i,k} * x_k)) / U_{i,i}
        var x = new Vector<T>(b.Length);
        for (var i = x.Length - 1; i >= 0; i--)
        {
            var row = _lu.Row(_order[i]);
            x[i] = (y[i] - TensorPrimitives.Dot(row[(i + 1)..], x.AsSpan()[(i + 1)..])) / row[i];
        }

        return x;
    }

    /// <summary>Finds x where A^T * x = b.</summary>
    private Vector<T> SubstituteTransposed(Vector<T> b)
    {
        // (L * U)^T = U^T * L^T, so solve U^T * y = b from the top down, and then L^T * x = y from the bottom up
        // row i of U is column i of U^T, so once y_i is known, subtract its terms from the equations that are left
        var y = Vector<T>.From(b.AsSpan());
        for (var i = 0; i < y.Length; i++)
        {
            var row = _lu.Row(_order[i]);
            y[i] /= row[i];

            var below = y.AsWritableSpan()[(i + 1)..];
            Entries.MultiplyAdd(row[(i + 1)..], -y[i], below, below);
        }

        // the unknowns of A^T are the rows of A, so put them back from the order in which they were used
        var x = new Vector<T>(b.Length);
        for (var i = x.Length - 1; i >= 0; i--)
        {
            x[_order[i]] = y[i];

            var above = y.AsWritableSpan()[..i];
            Entries.MultiplyAdd(_lu.Row(_order[i])[..i], -y[i], above, above);
        }

        return x;
    }

    /// <summary>
    /// Finds the unused row whose entry in column k has the largest magnitude, |x|: its distance from 0.
    /// </summary>
    private static int FindPivot(Matrix<T> lu, int[] order, int k)
    {
        // a tiny pivot loses digits. Take 1e-20 * x + y = 1 and x + y = 2, where x and y are both almost exactly 1
        // without a swap, the second becomes (1 - 1e20) * y = 2 - 1e20, and both sides round to -1e20
        // the 2 is lost: y = 1, then 1e-20 * x = 1 - 1 gives x = 0
        var best = k;
        for (var i = k + 1; i < order.Length; i++)
        {
            if (Magnitude(lu[order[i], k]) > Magnitude(lu[order[best], k])) best = i;
        }

        return best;
    }

    /// <summary>Takes a multiple of the pivot row from another row, so that unknown k disappears from it.</summary>
    private static void Eliminate(Matrix<T> lu, int pivotRow, int otherRow, int k)
    {
        var multiple = lu[otherRow, k] / lu[pivotRow, k];

        var pivotRest = lu.Row(pivotRow)[(k + 1)..];
        var otherRest = lu.WritableRow(otherRow)[(k + 1)..];
        Entries.MultiplyAdd(pivotRest, -multiple, otherRest, otherRest);

        // entry k is now 0, so its place is free to hold the multiple, which is an entry of L
        lu[otherRow, k] = multiple;
    }

    /// <summary>True if pivot k may be only the rounding error of the subtractions that made it.</summary>
    private static bool IsRoundingError(Matrix<T> lu, int[] order, int k)
    {
        // the pivot is an entry of A after taking away L_{k,j} * U_{j,k} for each j < k
        // in [0.3, 0.9; 0.1, 0.3] that is 0.3 - (0.1 / 0.3) * 0.9, which should be 0, but rounding leaves about -6e-17
        var taken = 0.0;
        for (var j = 0; j < k; j++)
        {
            taken += Magnitude(lu[order[k], j] * lu[order[j], k]);
        }

        // each step rounds by about epsilon * taken
        // allow 10 times that, because what is taken away has errors from earlier steps
        var error = 10 * Rounding.MachineEpsilonAsDouble<T>() * taken;
        return Conditioning.IsTooUncertain(error, Magnitude(lu[order[k], k]));
    }
}
