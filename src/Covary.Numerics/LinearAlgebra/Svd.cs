using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.AxisDirection;
using static Covary.Numerics.LinearAlgebra.JacobiRotations;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The singular value decomposition: splits a matrix $A$ of any shape into $U S V^T$, which shows how much it stretches
/// space, and in which directions.
/// </summary>
/// <remarks>
/// A matrix sends a circle to an ellipse. $V$ holds the directions in the circle that become the axes of the ellipse,
/// $U$ holds the directions of those axes, and $S$ holds the singular values, how much each one was stretched.
/// <para>
/// Setting all but the $k$ largest values to 0 before multiplying gives the closest matrix to $A$ of rank $k$.
/// </para>
/// <para>The time grows with $n^3$ for $n$ rows and columns, so it suits up to a few hundred.</para>
/// </remarks>
public sealed class Svd<T> where T : IFloatingPointIeee754<T>
{
    private Svd(Vector<T> values, Matrix<T> leftVectors, Matrix<T> rightVectors)
    {
        Values = values;
        LeftVectors = leftVectors;
        RightVectors = rightVectors;

        // work these out now, because the caller may change Values
        Rank = values.ToArray().Count(value => value > T.Zero);
        ConditionNumber = Rank < values.Length ? T.PositiveInfinity
            : values.Length == 0 ? T.One
            : values[0] / values[^1];
    }

    /// <summary>
    /// The singular values, from the largest to the smallest, with one for each row or column of $A$, whichever has
    /// fewer. None is negative.
    /// </summary>
    /// <remarks>
    /// For $m$ by $n$ entries and a machine epsilon $\epsilon$, a value of at most $10 \sqrt{mn}\,\epsilon$ times the
    /// largest entry of $A$ becomes exactly 0, because rounding error alone can be that large. For 3 by 3 doubles that
    /// is $7 \times 10^{-15}$, so $\begin{pmatrix} 1 &amp; 0 \\ 0 &amp; 10^{-20} \end{pmatrix}$ has the values 1 and 0.
    /// </remarks>
    public Vector<T> Values { get; }

    /// <summary>
    /// $U$, with one column for each value: $Av_k = s_k u_k$, where $u_k$ is column $k$ here, $v_k$ that of
    /// RightVectors and $s_k$ is <c>Values[k]</c>. The columns are orthonormal: each has length 1, and any two are
    /// orthogonal (at right angles).
    /// </summary>
    public Matrix<T> LeftVectors { get; }

    /// <summary>
    /// $V$, and not $V^T$, with one column for each value: <c>RightVectors.Column(k)</c> is the direction that $A$
    /// stretches by <c>Values[k]</c>. The columns are orthonormal.
    /// </summary>
    /// <remarks>
    /// If $A$ has more columns than rows, some directions that it sends to 0 are missing:
    /// $\begin{pmatrix} 1 &amp; 1 \end{pmatrix}$ gives only $(1, 1) / \sqrt{2}$. Reversing a column here and in
    /// LeftVectors changes nothing, so the sign is chosen to make the largest entry here positive, or the first of them
    /// if several are within 1%. If two values are equal, their columns are one pair of many.
    /// </remarks>
    public Matrix<T> RightVectors { get; }

    /// <summary>
    /// How many linearly independent columns $A$ has, to within rounding, which is the number of singular values above
    /// 0. Rows give the same number.
    /// </summary>
    public int Rank { get; }

    /// <summary>
    /// The largest singular value divided by the smallest: how many times larger the relative error of $x$ can be than
    /// that of $b$, when $Ax = b$. With $10^6$, $x$ can lose 6 digits. This is the condition number for the 2-norm.
    /// </summary>
    /// <remarks>
    /// It is infinite if a value is 0, so also if $A$ is so nearly singular that rounding could be all of the smallest
    /// value. The unit of $A$ makes no difference, but the units of single rows and columns do.
    /// </remarks>
    public T ConditionNumber { get; }

    /// <summary>Splits $A$ into $USV^T$. It can have any shape, and its columns can be linearly dependent.</summary>
    /// <exception cref="CalculationException">The rotations do not converge.</exception>
    public static Svd<T> Factorize(Matrix<T> a)
    {
        CheckFinite(a, nameof(a));

        // if A = U * S * V^T then A^T = V * S * U^T, so for a wide matrix use A^T, and swap U and V at the end
        var isWide = a.Rows < a.Columns;
        var tall = isWide ? a.Transpose() : a;
        var columns = tall.Transpose(); // row k is column k

        // make the largest entry 1, so that squaring cannot overflow, and undo that at the end
        var largest = columns.LargestMagnitude;
        var scale = largest == T.Zero ? T.One : largest;

        // the image of an axis is A * axis. For the standard basis, [1, 0] and [0, 1], the images are the columns of A
        // rotate the axes, two at a time, until the images are orthogonal too. This is the one-sided Jacobi method
        // then image_k = value_k * u_k, so its length is the singular value, and its direction is a column of U
        var n = tall.Columns;
        var axes = Matrix<T>.Identity(n); // row k is axis k
        var images = columns / scale; // row k is the image of axis k
        var negligible = LengthOfError(a.Rows * a.Columns); // an image this short is only rounding error
        MakeOrthogonal(images, axes, negligible);

        var order = Enumerable.Range(0, n).OrderByDescending(k => TensorPrimitives.Norm(images.Row(k))).ToArray();
        var sortedAxes = Matrix<T>.Create(n, n, (k, i) => axes[order[k], i]);
        var directions = new Matrix<T>(n, tall.Rows); // row k is the direction of the image of sorted axis k
        var values = new Vector<T>(n);
        for (var k = 0; k < n; k++)
        {
            var image = images.Row(order[k]);
            var length = TensorPrimitives.Norm(image);
            if (length <= negligible)
            {
                // the value is 0, so any direction that is orthogonal to the others will do
                AddOrthogonalRow(directions, k);
                continue;
            }

            values[k] = length * scale;
            Entries.Divide(image, length, directions.WritableRow(k));
        }

        var (left, right) = isWide ? (sortedAxes, directions) : (directions, sortedAxes);
        var signs = Vector<T>.Create(n, k => FixedSign(right.Row(k)));

        return new Svd<T>(
            values,
            Matrix<T>.Create(a.Rows, n, (i, k) => signs[k] * left[k, i]),
            Matrix<T>.Create(a.Columns, n, (i, k) => signs[k] * right[k, i]));
    }

    private static void MakeOrthogonal(Matrix<T> images, Matrix<T> axes, T negligible)
    {
        // the dot products of the images are the entries of A^T * A, so this makes the rotations that SymmetricEigen
        // would make for A^T * A, but never builds it. Its eigenvalues are the squares of the singular values, so 1 and
        // 1e-9 become 1 and 1e-18, and a double loses the 1e-18 in any sum with the 1

        // rounding leaves about this much in the cosine of the angle between two orthogonal images
        var negligibleCosine = LengthOfError(images.Columns);

        // this ends for the reason given in SymmetricEigen
        RotateEveryPair(images.Rows, (p, q) =>
        {
            var lengthP = TensorPrimitives.Norm(images.Row(p));
            var lengthQ = TensorPrimitives.Norm(images.Row(q));
            if (lengthP <= negligible || lengthQ <= negligible) return false;

            // image_p . image_q = length_p * length_q * cos(the angle between them)
            var dot = TensorPrimitives.Dot(images.Row(p), images.Row(q));
            if (T.Abs(dot) <= negligibleCosine * lengthP * lengthQ) return false;

            var (c, s) = FindRotation(lengthP * lengthP, lengthQ * lengthQ, dot);
            RotateRows(axes, p, q, c, s);
            RotateRows(images, p, q, c, s);
            return true;
        });
    }

    /// <summary>Fills row k, which is 0, with a direction orthogonal to the rows before it.</summary>
    private static void AddOrthogonalRow(Matrix<T> directions, int k)
    {
        // take an axis of the standard basis, and subtract the part of it that lies along each direction found so far
        // the squares of column i add up to how much of axis i is lost, so start with the axis that loses the least
        var axis = Enumerable.Range(0, directions.Columns).MinBy(i => directions.Column(i).SquaredNorm);
        var row = directions.WritableRow(k);
        row[axis] = T.One;

        // as in Qr, rounding error is large next to a short remainder. A second pass corrects that
        for (var pass = 0; pass < 2; pass++)
        {
            for (var j = 0; j < k; j++)
            {
                var direction = directions.Row(j);
                Entries.MultiplyAdd(direction, -TensorPrimitives.Dot(direction, row), row, row);
            }
        }

        Entries.Divide(row, TensorPrimitives.Norm(row), row);
    }

    /// <summary>
    /// The length that rounding error alone can leave in a vector that should have nothing left, if it was made from
    /// values of at most 1.
    /// </summary>
    private static T LengthOfError(int entries)
    {
        // each value keeps an error of a few epsilon. Allow 10
        // a vector with that error in every entry has a length of root(entries) * 10 * epsilon
        return T.CreateChecked(10) * Rounding.MachineEpsilon<T>() * T.Sqrt(T.CreateChecked(entries));
    }
}
