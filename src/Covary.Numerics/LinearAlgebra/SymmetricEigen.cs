using System.Numerics;
using static Covary.Numerics.LinearAlgebra.AxisDirection;
using static Covary.Numerics.LinearAlgebra.JacobiRotations;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Finds the eigenvectors $v$ of a symmetric matrix $A$, the directions it only stretches, and the eigenvalues
/// $\lambda$, how much it stretches each one: $Av = \lambda v$.
/// </summary>
/// <remarks>
/// $\begin{pmatrix} 2 &amp; 1 \\ 1 &amp; 2 \end{pmatrix}$ sends $(1, 1)$ to $(3, 3)$, which is $3\,(1, 1)$. So $(1, 1)$
/// is an eigenvector, and its eigenvalue is 3. For the covariance of some data, the eigenvectors are the principal
/// components: the first is the direction in which the data varies most, and its eigenvalue is the variance in that
/// direction.
/// <para><see cref="HermitianEigen"/> takes a complex matrix, and <see cref="Eigen"/> any square one.</para>
/// <para><see cref="GeneralizedSymmetricEigen{T}"/> compares two matrices, as in $Ax = \lambda Bx$.</para>
/// <para>The time grows with $n^3$ for $n$ rows, so it suits up to a few hundred.</para>
/// </remarks>
public sealed class SymmetricEigen<T> where T : IFloatingPointIeee754<T>
{
    private SymmetricEigen(Vector<T> values, Matrix<T> vectors)
    {
        Values = values;
        Vectors = vectors;
    }

    /// <summary>
    /// The eigenvalues, from the largest to the smallest. A negative one reverses its vector. Rounding can make a value
    /// that should be 0 slightly negative.
    /// </summary>
    public Vector<T> Values { get; }

    /// <summary>
    /// The eigenvectors: <c>Vectors.Column(k)</c> is the vector that belongs to <c>Values[k]</c>. They are orthonormal
    /// (of length 1 and at right angles), so $A = VDV^T$, where $V$ is this matrix and $D$ has Values on its diagonal.
    /// </summary>
    /// <remarks>
    /// The opposite of an eigenvector is one too, so the sign is chosen to make the largest entry positive, or the
    /// first of them if several are within 1%. If two values are equal, every direction in the plane of their vectors
    /// is an eigenvector, and you get one pair of many.
    /// </remarks>
    public Matrix<T> Vectors { get; }

    /// <summary>
    /// Factorises a symmetric matrix into $VDV^T$, its eigendecomposition. The entries on and below the diagonal are
    /// used.
    /// </summary>
    /// <remarks>
    /// The entries above the diagonal may differ from those by rounding. For a double that is
    /// $6 \times 10^{-6} \sqrt{|a_{i,i} a_{j,j}|}$, or $10^{-12}$ of the largest entry if that is more. An eigenvalue
    /// smaller than the difference may have no certain digit.
    /// </remarks>
    /// <exception cref="CalculationException">The rotations do not converge.</exception>
    public static SymmetricEigen<T> Factorize(Matrix<T> a)
    {
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));
        CheckSymmetricToTheLargest(a, nameof(a));

        // entry (i, j) of a matrix is axis_i^T * A * axis_j, so rotating the axes changes the entries of the same A
        // if every axis is an eigenvector, that is axis_i^T * (value_j * axis_j), and 0 when i and j differ,
        // because the axes are orthogonal
        // so rotate the axes, two at a time, until only the diagonal is left. This is the Jacobi method
        var n = a.Rows;
        var axes = Matrix<T>.Identity(n); // row k is axis k

        // the two halves may differ by rounding, so use the lower one for both
        var rotated = Matrix<T>.CreateSymmetric(n, (i, j) => a[i, j]);
        Diagonalize(rotated, axes);

        var order = Enumerable.Range(0, n).OrderByDescending(k => rotated[k, k]).ToArray();
        var signs = order.Select(k => FixedSign(axes.Row(k))).ToArray();

        return new SymmetricEigen<T>(
            Vector<T>.Create(n, k => rotated[order[k], order[k]]),
            Matrix<T>.Create(n, n, (i, k) => signs[k] * axes[order[k], i]));
    }

    private static void Diagonalize(Matrix<T> rotated, Matrix<T> axes)
    {
        // a rotation makes one entry 0, but a later one can bring part of it back, so go through them all several times
        // this ends, because a rotation keeps the sum of the squares of all the entries, as it keeps a vector's length
        // each one moves 2 * entry^2 of that sum onto the diagonal for good, so what is off the diagonal runs out
        var epsilon = Rounding.MachineEpsilon<T>();
        RotateEveryPair(rotated.Rows, (p, q) =>
        {
            // compare an entry with the diagonal entries of its own two axes, and not with the largest of the matrix
            // a variable in small units has only small entries, and they still decide which way its axes point
            var size = T.Sqrt(T.Abs(rotated[p, p])) * T.Sqrt(T.Abs(rotated[q, q]));
            if (T.Abs(rotated[p, q]) <= epsilon * size) return false;

            RotateAxes(rotated, axes, p, q);
            return true;
        });
    }

    /// <summary>Rotates axes p and q, in the plane they span, so that entry (p, q) becomes 0.</summary>
    private static void RotateAxes(Matrix<T> rotated, Matrix<T> axes, int p, int q)
    {
        var (c, s) = FindRotation(rotated[p, p], rotated[q, q], rotated[p, q]);
        RotateRows(axes, p, q, c, s);

        // an entry has an axis on each side, so rotate the rows, and then the columns
        // in rows p and q, the columns change only entries p and q
        RotateRows(rotated, p, q, c, s);
        rotated[p, p] = c * rotated[p, p] - s * rotated[p, q];
        rotated[q, q] = s * rotated[q, p] + c * rotated[q, q];

        // these are now 0 except for rounding error
        rotated[p, q] = T.Zero;
        rotated[q, p] = T.Zero;

        // the matrix is still symmetric, so the rest of columns p and q is already in the rows
        var rowP = rotated.Row(p);
        var rowQ = rotated.Row(q);
        for (var k = 0; k < rotated.Rows; k++)
        {
            rotated[k, p] = rowP[k];
            rotated[k, q] = rowQ[k];
        }
    }
}
