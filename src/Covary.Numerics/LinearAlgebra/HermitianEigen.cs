using static Covary.Numerics.LinearAlgebra.AxisDirection;
using static Covary.Numerics.LinearAlgebra.JacobiRotations;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Finds the eigenvalues and eigenvectors of a Hermitian matrix: a complex one where entry $(j, i)$ is the conjugate of
/// $(i, j)$, $a_{ji} = \overline{a_{ij}}$, so its diagonal is real. The eigenvalues are real too.
/// </summary>
/// <remarks>
/// In quantum mechanics they are what a measurement can give. The spin of an electron along $y$ belongs to
/// $\begin{pmatrix} 0 &amp; -i \\ i &amp; 0 \end{pmatrix}$, which sends $(1, i)$ to $(1, i)$, and $(1, -i)$ to
/// $(-1, i)$. So the eigenvalues are 1 and -1: the spin is up or down, by half of Planck's reduced constant.
/// <para><see cref="SymmetricEigen{T}"/> does the same for a real matrix.</para>
/// <para>The time grows with $n^3$ for $n$ rows, so it suits up to a few hundred.</para>
/// </remarks>
public sealed class HermitianEigen
{
    private HermitianEigen(Vector<double> values, Matrix<Complex> vectors)
    {
        Values = values;
        Vectors = vectors;
    }

    /// <summary>
    /// The eigenvalues, from the largest to the smallest. Rounding can make a value that should be 0 slightly negative.
    /// </summary>
    public Vector<double> Values { get; }

    /// <summary>
    /// The eigenvectors: <c>Vectors.Column(k)</c> is the vector that belongs to <c>Values[k]</c>. They are orthonormal:
    /// each has length 1, and the inner product of two is 0. So $A = VDV^H$, where $V$ is this matrix, $V^H$ its
    /// conjugate transpose, and $D$ has Values on its diagonal.
    /// </summary>
    /// <remarks>
    /// Any multiple of an eigenvector is one too, so its largest entry is made real and positive, or the first of them
    /// if several are within 1%. If two values are equal, every combination of their vectors is an eigenvector, and you
    /// get one pair of many.
    /// </remarks>
    public Matrix<Complex> Vectors { get; }

    /// <summary>
    /// Factorises a Hermitian matrix into $VDV^H$, its eigendecomposition. The entries below the diagonal and the real
    /// parts of the diagonal are used. The rest may differ by rounding, as in <see cref="SymmetricEigen{T}"/>.
    /// </summary>
    /// <exception cref="CalculationException">The rotations do not converge.</exception>
    public static HermitianEigen Factorize(Matrix<Complex> a)
    {
        CheckSquare(a, nameof(a));
        CheckFinite(a, nameof(a));
        CheckHermitian(a, nameof(a));

        // entry (i, j) of a matrix is axis_i^H * A * axis_j, so rotating the axes changes the entries of the same A
        // if every axis is an eigenvector, only the diagonal is left. This is the Jacobi method, as in SymmetricEigen
        var n = a.Rows;
        var axes = Matrix<Complex>.Identity(n); // row k is axis k

        // the two halves may differ by rounding, so use the lower one for both
        var rotated = Matrix<Complex>.Create(n, n, (i, j) =>
            i == j ? a[i, i].Real : i > j ? a[i, j] : Complex.Conjugate(a[j, i]));
        Diagonalize(rotated, axes);

        var order = Enumerable.Range(0, n).OrderByDescending(k => rotated[k, k].Real).ToArray();
        var phases = order.Select(k => FixedPhase(axes.Row(k))).ToArray();

        return new HermitianEigen(
            Vector<double>.Create(n, k => rotated[order[k], order[k]].Real),
            Matrix<Complex>.Create(n, n, (i, k) => phases[k] * axes[order[k], i]));
    }

    private static void Diagonalize(Matrix<Complex> rotated, Matrix<Complex> axes)
    {
        var epsilon = Rounding.MachineEpsilon<double>();
        RotateEveryPair(rotated.Rows, (p, q) =>
        {
            // compare an entry with the diagonal entries of its own two axes, which may have small units
            var size = Math.Sqrt(Math.Abs(rotated[p, p].Real)) * Math.Sqrt(Math.Abs(rotated[q, q].Real));
            if (rotated[p, q].Magnitude <= epsilon * size) return false;

            MakeReal(rotated, axes, p, q);
            RotateAxes(rotated, axes, p, q);
            return true;
        });
    }

    /// <summary>Multiplies axis q by a number of length 1, so that entry (p, q) becomes real and above 0.</summary>
    private static void MakeReal(Matrix<Complex> rotated, Matrix<Complex> axes, int p, int q)
    {
        // conj(z) * z = |z|^2, so the phase conj(z) / |z| turns z into |z|. For z = i it is -i, and -i * i = 1
        // entry (q, k) is axis_q^H * A * axis_k, which conjugates axis q, so row q gets the conjugate of the phase
        var phase = Complex.Conjugate(rotated[p, q]) / rotated[p, q].Magnitude;
        for (var k = 0; k < axes.Rows; k++)
        {
            axes[q, k] *= phase;
            rotated[k, q] *= phase;
            rotated[q, k] *= Complex.Conjugate(phase);
        }
    }

    /// <summary>Rotates axes p and q, in the plane they span, so that the real entry (p, q) becomes 0.</summary>
    private static void RotateAxes(Matrix<Complex> rotated, Matrix<Complex> axes, int p, int q)
    {
        var (c, s) = FindRotation(rotated[p, p].Real, rotated[q, q].Real, rotated[p, q].Real);
        RotateRows<Complex>(axes, p, q, c, s);
        RotateRows<Complex>(rotated, p, q, c, s);
        RotateColumns<Complex>(rotated, p, q, c, s);

        // these are now 0 except for rounding error
        rotated[p, q] = 0;
        rotated[q, p] = 0;
    }
}
