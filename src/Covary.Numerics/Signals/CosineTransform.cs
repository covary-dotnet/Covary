using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Signals.FourierTransform;
using static Covary.Numerics.ValueChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Signals;

/// <summary>
/// The discrete cosine transform (DCT): a signal as a sum of cosines, each flat at both ends. For $n$ samples $x_t$,
/// $X_k = \sum_t x_t \cos(\pi k (t + \tfrac{1}{2}) / n)$. A smooth signal needs only the first few. It is used to
/// compress sound and images, to smooth, and for heat between insulated ends.
/// </summary>
/// <remarks>
/// A <see cref="FourierTransform"/> takes the signal to repeat, so a jump from its end back to its start puts something
/// in every wave. This one takes it to turn back at its ends, as in a mirror, where there is no jump.
/// <para>
/// Forward is type 2, and Inverse is type 3. Only Inverse divides by $n$. Wave $k$ makes $k / 2$ turns along the
/// signal, and one with an amplitude of 3 puts $\tfrac{3}{2} n$ in entry $k$. Entry 0 is the sum of the samples.
/// </para>
/// </remarks>
public static class CosineTransform
{
    /// <summary>
    /// Finds how much of each cosine is in the signal. Entry $k$ is
    /// $X_k = \sum_t x_t \cos(\pi k (t + \tfrac{1}{2}) / n)$, for a signal $x$.
    /// </summary>
    public static Vector<double> Forward(ReadOnlySpan<double> signal)
    {
        CheckValues(signal, nameof(signal));

        // put the even times first, and then the odd ones backwards: a, b, c, d becomes a, c, d, b
        // place p then has time t = 2p, where the angle is 2 * pi * k * p / n + pi * k / (2 * n)
        // in the second half t = 2n - 1 - 2p, where the angle is 2 * pi * k less that, and its cosine is the same
        // so entry k is the real part of z_k = exp(-pi * i * k / (2 * n)) * fourier_k
        var n = signal.Length;
        var reordered = new Vector<Complex>(n);
        for (var t = 0; t < n; t++)
        {
            reordered[Place(t, n)] = signal[t];
        }

        var fourier = FourierTransform.Forward(reordered);

        return Vector<double>.Create(n, k => (RootOfUnity(-k, 4L * n) * fourier[k]).Real);
    }

    /// <summary>
    /// Undoes <see cref="Forward(ReadOnlySpan{double})"/>. Sample $t$ is
    /// $x_t = \tfrac{1}{n} (X_0 + 2 \sum_{k \ge 1} X_k \cos(\pi k (t + \tfrac{1}{2}) / n))$.
    /// </summary>
    public static Vector<double> Inverse(ReadOnlySpan<double> transform)
    {
        CheckValues(transform, nameof(transform));

        // the imaginary part of z_k is in the transform too. For real samples fourier_{n - k} is the conjugate of
        // fourier_k, and exp(-pi * i / 2) = -i. So z_{n - k} = -i * conjugate(z_k), and its real part is minus the
        // imaginary part of z_k
        var n = transform.Length;
        var fourier = new Vector<Complex>(n) { [0] = transform[0] };
        for (var k = 1; k < n; k++)
        {
            fourier[k] = RootOfUnity(k, 4L * n) * new Complex(transform[k], -transform[n - k]);
        }

        var reordered = FourierTransform.Inverse(fourier);

        return Vector<double>.Create(n, t => reordered[Place(t, n)].Real);
    }

    /// <summary>
    /// The transform in two dimensions, such as for an image. For $m$ rows and $n$ columns, entry $(k, l)$ is
    /// $\sum_{s,t} x_{st} \cos(\pi k (s + \tfrac{1}{2}) / m) \cos(\pi l (t + \tfrac{1}{2}) / n)$.
    /// </summary>
    public static Matrix<double> Forward(Matrix<double> grid)
    {
        CheckGrid(grid, nameof(grid));

        return TransformRowsAndColumns(grid, row => Forward(row));
    }

    /// <summary>Undoes <see cref="Forward(Matrix{double})"/>.</summary>
    public static Matrix<double> Inverse(Matrix<double> transform)
    {
        CheckGrid(transform, nameof(transform));

        return TransformRowsAndColumns(transform, row => Inverse(row));
    }

    /// <summary>Times 0, 2, 4, ... go to the front, in order, and 1, 3, 5, ... to the back, backwards.</summary>
    private static int Place(int t, int n) => t % 2 == 0 ? t / 2 : n - 1 - t / 2;
}
