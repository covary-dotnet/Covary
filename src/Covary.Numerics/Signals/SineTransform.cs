using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Signals.FourierTransform;
using static Covary.Numerics.ValueChecks;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Signals;

/// <summary>
/// The discrete sine transform (DST): a signal as a sum of sines, each 0 at both ends. For $n$ samples $x_t$,
/// $X_k = \sum_t x_t \sin(\pi (k + 1)(t + 1) / (n + 1))$. It is for something that is held at 0 there, such as a
/// string, or a rod between two blocks of ice.
/// </summary>
/// <remarks>
/// Leave out the two ends, where the signal is 0: with $n$ samples, sample $t$ is at step $t + 1$ of $n + 1$ equal
/// steps. If the ends are not 0, use <see cref="CosineTransform"/>.
/// <para>
/// This is type 1. Entry $k$ makes $(k + 1) / 2$ turns from end to end, so entry 0 is a single arch. One with an
/// amplitude of 3 puts $\tfrac{3}{2} (n + 1)$ in its entry. The primes of $n + 1$ decide the time, so 1,023 samples are
/// quicker than 1,024.
/// </para>
/// </remarks>
public static class SineTransform
{
    /// <summary>
    /// Finds how much of each sine is in the signal. Entry $k$ is
    /// $X_k = \sum_t x_t \sin(\pi (k + 1)(t + 1) / (n + 1))$, for a signal $x$.
    /// </summary>
    public static Vector<double> Forward(ReadOnlySpan<double> signal)
    {
        CheckValues(signal, nameof(signal));

        // carry on past the end, upside down and backwards: a, b, c becomes 0, a, b, c, 0, -c, -b, -a
        // exp(-i * angle) - exp(i * angle) = -2i * sin(angle), so a sample and its opposite put
        // -2i * sample * sin(angle) in the Fourier transform. Its entry 0 is always 0, so start at 1
        var n = signal.Length;
        var extended = new Vector<Complex>(2 * (n + 1));
        for (var t = 0; t < n; t++)
        {
            extended[t + 1] = signal[t];
            extended[^(t + 1)] = -signal[t];
        }

        var fourier = FourierTransform.Forward(extended);

        // 0 - x and not -x, which would make -0 from 0
        return Vector<double>.Create(n, k => 0 - fourier[k + 1].Imaginary / 2);
    }

    /// <summary>Undoes <see cref="Forward(ReadOnlySpan{double})"/>.</summary>
    public static Vector<double> Inverse(ReadOnlySpan<double> transform)
    {
        CheckValues(transform, nameof(transform));

        // the sines are orthogonal with a squared norm of (n + 1) / 2, and k and t can change places in the sine
        // so it is the same sum again, divided by that
        return 2.0 / (transform.Length + 1) * Forward(transform);
    }

    /// <summary>
    /// The transform in two dimensions, such as for a plate whose edges are held at 0. For $m$ rows and $n$ columns,
    /// entry $(k, l)$ is $\sum_{s,t} x_{st} \sin(\pi (k + 1)(s + 1) / (m + 1)) \sin(\pi (l + 1)(t + 1) / (n + 1))$.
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
}
