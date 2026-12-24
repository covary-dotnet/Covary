using System.Numerics;
using static Covary.Numerics.LinearAlgebra.AxisDirection;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Solves the generalised eigenvalue problem A * x = value * B * x, for a symmetric A and a symmetric, positive
/// definite B. It gives the ways in which weights on springs can vibrate: A is their stiffness, and B their mass.
/// </summary>
/// <remarks>
/// Hang 2 kg on a spring of 4 N/m, and 1 kg below it on one of 2 N/m. Then A = [6, -2; -2, 2] and B = [2, 0; 0, 1].
/// For x = [1, 2], A * x = [2, 2] = 1 * B * x, and for x = [1, -1], A * x = [8, -4] = 4 * B * x. So the weights can
/// swing together, or against each other at twice the frequency, which is the root of the value: 1 and 2 radians
/// per second.
/// <para>Every motion must move some weight. For one that moves none there is no value, and B is singular.</para>
/// <para>Linear discriminant analysis is the same problem, with the spread between groups and that within them.</para>
/// <para>With B = I it is <see cref="SymmetricEigen{T}"/>. The time grows with n^3, as it does there.</para>
/// </remarks>
public sealed class GeneralizedSymmetricEigen<T> where T : IFloatingPointIeee754<T>
{
    private GeneralizedSymmetricEigen(Vector<T> values, Matrix<T> vectors)
    {
        Values = values;
        Vectors = vectors;
    }

    /// <summary>The eigenvalues, from the largest to the smallest, so the slowest vibration comes last.</summary>
    /// <remarks>
    /// Rounding moves each by about 1e-16 of the largest, so one that is far smaller has fewer digits. All of them have
    /// fewer if B is nearly singular.
    /// </remarks>
    public Vector<T> Values { get; }

    /// <summary>
    /// The eigenvectors: Vectors.Column(k) belongs to Values[k]. Each is scaled so that x^T * B * x = 1, and
    /// x^T * B * y = 0 for two of them. So V^T * B * V = I, and V^T * A * V has Values on its diagonal.
    /// </summary>
    /// <remarks>
    /// They are not at right angles, and not of length 1. As in <see cref="SymmetricEigen{T}"/>, the largest entry is
    /// positive, and equal values have vectors that are one choice of many.
    /// </remarks>
    public Matrix<T> Vectors { get; }

    /// <summary>Finds the values and the vectors where A * x = value * B * x.</summary>
    /// <param name="a">A symmetric matrix, such as a stiffness.</param>
    /// <param name="b">A symmetric, positive definite matrix of the same size, such as a mass or a covariance.</param>
    /// <exception cref="CalculationException">
    /// b is not positive definite, or so close to singular that rounding decides the answer: for n rows, under
    /// 10 * n * epsilon of a variance is left once the other variables are known.
    /// </exception>
    public static GeneralizedSymmetricEigen<T> Factorize(Matrix<T> a, Matrix<T> b)
    {
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));
        CheckSymmetricToTheLargest(a, nameof(a));
        CheckSquare(b, a.Rows, nameof(b));
        CheckFinite(b, nameof(b));
        CheckSymmetric(b, nameof(b));

        if (!Cholesky<T>.TryFactorize(b, out var cholesky))
            throw new CalculationException(
                "b is not positive definite, to within rounding. A mass or a covariance must be above 0 in every " +
                "direction, so look for a column that is a linear combination of the others, or for a wrong entry");

        // B = L * L^T, so W = L^-1 turns B into the identity: W * B * W^T = I
        // write x = W^T * y, and multiply A * x = value * B * x by W from the left:
        //     W * A * W^T * y = value * y
        // that is an ordinary problem, and it is still symmetric. For the springs it is [3, -root(2); -root(2), 2]
        var n = a.Rows;
        var w = cholesky.InverseLower();
        CheckEveryColumnAddsSomething(b, w);

        // the two halves of the product differ by rounding, so use the lower one for both
        var product = w * a * w.Transpose();
        var eigen = SymmetricEigen<T>.Factorize(Matrix<T>.CreateSymmetric(n, (i, j) => product[i, j]));

        // y^T * y = 1, and that is x^T * B * x
        var vectors = eigen.Vectors.Transpose() * w; // row k is vector k
        var signs = Enumerable.Range(0, n).Select(k => FixedSign(vectors.Row(k))).ToArray();

        return new GeneralizedSymmetricEigen<T>(
            eigen.Values, Matrix<T>.Create(n, n, (i, k) => signs[k] * vectors[k, i]));
    }

    /// <summary>Refuses a B where a column is a linear combination of the others, apart from rounding.</summary>
    private static void CheckEveryColumnAddsSomething(Matrix<T> b, Matrix<T> w)
    {
        // read B as a covariance. Once the other variables are known, 1 / (B^-1)_ii is left of the variance b_ii
        // B^-1 = W^T * W, so (B^-1)_ii is the sum of the squares in column i of W
        // rounding can change b_ii by about n * epsilon of itself. If that is a tenth of what is left, the largest
        // eigenvalues have no certain digit
        var rounding = T.CreateChecked(b.Rows) * Rounding.MachineEpsilon<T>();
        for (var i = 0; i < b.Rows; i++)
        {
            var column = w.Column(i);
            if (Conditioning.IsTooUncertain(rounding * b[i, i], T.One / column.Dot(column)))
                throw new CalculationException(
                    $"b is singular to within rounding: column {i} is nearly a linear combination of the others. " +
                    "If b is a covariance, leave that variable out of both matrices");
        }
    }
}
