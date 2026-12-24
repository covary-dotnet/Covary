using System.ComponentModel;
using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.LinearAlgebra.NumberSize;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The Frobenius norm (size) $\lVert A \rVert_F$ of a matrix, its pseudo-inverse $A^+$ and its exponential $e^A$.
/// </summary>
public static class MatrixOperations
{
    private const string TooUncertain =
        "Rounding could leave fewer than about 3 digits of this exponential, because the matrix is so large. Try " +
        "double if this is float. If the matrix is rates * time, a shorter time also helps";

    extension<T>(Matrix<T> matrix) where T : IFloatingPointIeee754<T>
    {
        /// <summary>
        /// The size of a matrix, $\sqrt{\sum_{i,j} a_{ij}^2}$, so the norm of $a - b$ is the distance between $a$ and
        /// $b$.
        /// </summary>
        /// <remarks>
        /// It is at least the spectral norm, the most that the matrix can stretch a vector, which is
        /// <c>Svd.Values[0]</c>.
        /// </remarks>
        public T FrobeniusNorm =>
            // row by row, because in one long sum of floats the rounding becomes larger than what each entry adds
            Vector<T>.Create(matrix.Rows, i => Vector<T>.From(matrix.Row(i)).Norm).Norm;

        /// <summary>
        /// The Moore-Penrose pseudo-inverse $P$, which every matrix has: $Pb$ is the $x$ that brings $Ax$ closest to
        /// $b$, and the shortest such $x$ if there are several. If $A$ has an inverse, and no singular value counts as
        /// 0, that is $P$.
        /// </summary>
        /// <remarks>
        /// $A = \begin{pmatrix} 1 &amp; 1 \end{pmatrix}$ has no inverse, because $x + y = 2$ has many solutions. $P$ is
        /// $\begin{pmatrix} 0.5 \\ 0.5 \end{pmatrix}$, and $P \cdot 2$ is the shortest, $(1, 1)$. Singular values that
        /// <see cref="Svd{T}.Values"/> gives as 0 count as 0 here too, so use units that make the entries about equally
        /// large.
        /// <para>
        /// To solve $Ax = b$, <see cref="Qr{T}"/> is more accurate if $A$ is nearly singular.
        /// </para>
        /// </remarks>
        public Matrix<T> PseudoInverse()
        {
            var svd = Svd<T>.Factorize(matrix);

            // A = U * S * V^T, and U and V are undone by their transposes, so P = V * S^-1 * U^T
            // the values after the first Rank are 0. A sends those directions to 0, and nothing can undo that, so
            // leave them out, and x has no part along them. That makes it the shortest
            var undone = Matrix<T>.Create(matrix.Columns, svd.Rank, (i, k) => svd.RightVectors[i, k] / svd.Values[k]);
            var left = Matrix<T>.Create(svd.Rank, matrix.Rows, (k, i) => svd.LeftVectors[i, k]);

            return undone * left;
        }
    }

    extension<T>(Matrix<T> matrix) where T : INumberBase<T>
    {
        /// <summary>
        /// The matrix exponential $e^A = I + A + A^2 / 2! + A^3 / 3! + \dots$, which says how a linear system moves. If
        /// $x$ changes at the rate $Ax$, it is $e^{At} x$ after a time $t$, or <c>(A * t).Exponential() * x</c>. It is
        /// not $e^a$ of each entry $a$. It throws if rounding could leave fewer than about 3 digits, as above a size of
        /// about $4.5 \cdot 10^{12}$, or 8,000 in <c>float</c>.
        /// </summary>
        /// <remarks>
        /// For $A = \begin{pmatrix} 0 &amp; -1 \\ 1 &amp; 0 \end{pmatrix}$, every $x$ moves at a right angle to itself,
        /// so $e^{At}$ is the rotation by $t$ radians,
        /// $\begin{pmatrix} \cos t &amp; -\sin t \\ \sin t &amp; \cos t \end{pmatrix}$.
        /// <para>
        /// The error is compared with the largest entries. A small one beside them can be all rounding error, and so
        /// can a product with a vector in which they cancel. This does not say so.
        /// </para>
        /// <para>
        /// The size of $A$ is the larger of $\lVert A^2 \rVert^{1/2}$ and $\lVert A^3 \rVert^{1/3}$, where
        /// $\lVert \cdot \rVert$ is the largest row sum of magnitudes. Units that make the entries about equally large
        /// make it smaller. There is no limit for up to 16 variables that can be put in an order where each changes
        /// only with later ones, such as position, speed and acceleration.
        /// </para>
        /// </remarks>
        /// <exception cref="CalculationException">
        /// An entry, or a step on the way to it, is too large to store, or rounding could leave fewer than about 3
        /// digits.
        /// </exception>
        public Matrix<T> Exponential()
        {
            CheckCanDivide(matrix, nameof(matrix));
            CheckSquare(matrix, nameof(matrix));
            CheckFinite(matrix, nameof(matrix));

            // for large entries the series loses every digit: e^-30 is 1e-13, but its terms go up to 8e11 and cancel
            // so halve A until its powers are small, add up the terms, and square the sum once for each halving. That
            // is e^A, because e^A = e^(A / 2) * e^(A / 2). It is called scaling and squaring
            //
            // measure a power by its largest row sum. That of a product is at most the product of theirs, and each
            // power from A^2 on is a product of squares and cubes, so if those two are at most 1, all of them are
            // [1, 1e6; 0, -1] takes 7 halvings for that, where A itself would take 20, and each costs some accuracy
            var square = matrix * matrix;
            var size = Math.Max(Math.Sqrt(LargestRowSum(square)), Math.Cbrt(LargestRowSum(square * matrix)));
            var halvings = size > 1 ? (int)Math.Ceiling(Math.Log2(size)) : 0;

            // the series begins with 1, which rounds away the end of a small entry, and each squaring doubles what that
            // costs. For [-1, 1; 1, -1] * 1e20 all the tries below would agree, on 0 in place of 0.5
            var epsilon = Rounding.MachineEpsilonAsDouble<T>();
            if (!(epsilon * size <= 0.001))
            {
                // but if A^16 = 0, the series ends within the 18 terms below however large A is, so it needs no
                // halvings. For position, speed and acceleration, A^3 = 0
                // take the magnitudes of the entries, or terms that cancel in rounding could make a power 0
                var power = Matrix<T>.Create(matrix.Rows, matrix.Rows, (i, j) => T.Abs(matrix[i, j]));
                for (var k = 1; k < 16; k *= 2) power *= power;

                if (LargestRowSum(power) != 0) throw new CalculationException(TooUncertain);

                halvings = 0;
            }

            var result = HalveAndSquare(matrix, halvings);
            var largest = LargestRowSum(result);
            if (!double.IsFinite(largest))
                throw new CalculationException(
                    "This exponential, or a step on the way to it, has an entry that is too large for " +
                    $"{typeof(T).Name}. If the matrix is rates * time, take a shorter time");

            // nothing in an answer shows how much of it is rounding. So work it out again, with every entry larger or
            // smaller by epsilon, and more halvings. Every step then rounds differently, and where that matters, the
            // answers disagree
            // two can also be close by chance, so try twice, and ask for 3 digits
            for (var attempt = 1; attempt <= 2; attempt++)
            {
                var nudged = Matrix<T>.Create(matrix.Rows, matrix.Rows, (i, j) => matrix[i, j] *
                    T.CreateChecked(1 + epsilon * Math.Sign(Math.Sin(attempt * (i * matrix.Rows + j + 1)))));
                var again = HalveAndSquare(nudged, halvings + attempt);
                if (!(LargestRowSum(again - result) <= 0.001 * largest)) throw new CalculationException(TooUncertain);
            }

            return result;
        }

        /// <summary>
        /// The matrix with f of column j as its column j. It needs the length of f, because there may be no columns.
        /// </summary>
        internal Matrix<T> MapColumns(int length, Func<Vector<T>, Vector<T>> f)
        {
            var result = new Matrix<T>(length, matrix.Columns);
            for (var j = 0; j < matrix.Columns; j++)
            {
                var column = f(matrix.Column(j));
                for (var i = 0; i < length; i++)
                {
                    result[i, j] = column[i];
                }
            }

            return result;
        }
    }

    extension<T>(Matrix<T> matrix) where T : INumber<T>
    {
        /// <summary>The size of the entry furthest from 0, or NaN if any entry is NaN.</summary>
        internal T LargestMagnitude
        {
            get
            {
                var largest = T.Zero;
                for (var i = 0; i < matrix.Rows; i++)
                {
                    largest = T.Max(largest, T.Abs(TensorPrimitives.MaxMagnitude(matrix.Row(i))));
                }

                return largest;
            }
        }
    }

    /// <summary>What Matrix&lt;double&gt; a = [[1, 2], [3, 4]] calls. It does the same as Matrix.From.</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    public static Matrix<T> CreateMatrix<T>(ReadOnlySpan<T[]> rows) where T : INumberBase<T> => Matrix<T>.From(rows);

    /// <summary>Takes the average of (i, j) and (j, i).</summary>
    internal static Matrix<double> Symmetric(Matrix<double> matrix) => (matrix + matrix.Transpose()) / 2;

    private static Matrix<T> HalveAndSquare<T>(Matrix<T> a, int halvings) where T : INumberBase<T>
    {
        // the terms are halved^k / k!, and the first that is left out is at most 1 / 19!, or 8e-18
        var halved = a / T.CreateChecked(Math.ScaleB(1, halvings));
        var term = Matrix<T>.Identity(a.Rows);
        var result = term;
        for (var k = 1; k <= 18; k++)
        {
            term = term * halved / T.CreateChecked(k);
            result += term;
        }

        for (var k = 0; k < halvings; k++)
        {
            result *= result;
        }

        return result;
    }

    /// <summary>The largest sum of magnitudes in a row, or NaN if any entry is NaN.</summary>
    private static double LargestRowSum<T>(Matrix<T> matrix) where T : INumberBase<T> =>
        LargestMagnitude(Vector<T>.Create(matrix.Rows, i => TensorPrimitives.SumOfMagnitudes(matrix.Row(i))));
}
