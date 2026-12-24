using Covary.Numerics.Arithmetic;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.LinearAlgebra.MatrixChecks;
using static Covary.Numerics.ValueChecks;
using BitOperations = System.Numerics.BitOperations;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Signals;

/// <summary>
/// The discrete Fourier transform (DFT): how much of each frequency there is in a signal, a list of $n$ samples $x_t$
/// taken at equal intervals. It is $X_k = \sum_t x_t e^{-2\pi i k t / n}$, worked out as a fast Fourier transform
/// (FFT).
/// </summary>
/// <remarks>
/// The signs, scaling and order match NumPy. Only Inverse divides by $n$, and negative frequencies come last: for
/// $n = 8$ the entries are waves 0, 1, 2, 3, 4, -3, -2 and -1. Wave $k$ has a frequency of $k f_s / n$, for a sample
/// rate $f_s$. The time grows as $n \log n$. A prime factor of $n$ above 175 makes it 5 to 20 times as long.
/// </remarks>
public static class FourierTransform
{
    // a split into p parts takes about n * p steps. From about 170 parts, or 200 for 10,000 samples, three transforms
    // of a longer length become quicker
    private const int LargestFactor = 175;

    /// <summary>
    /// Finds how much of each wave is in the signal. Entry $k$ is the inner product of wave $k$ and the signal:
    /// $X_k = \sum_t x_t e^{-2\pi ikt / n}$.
    /// </summary>
    /// <remarks>
    /// For an array of real samples, write <c>Forward([.. samples])</c>. Entry $n - k$ is then the conjugate of entry
    /// $k$, for $k$ from 1, so entries 0 to $n / 2$ say it all. For the amplitude of each frequency, use
    /// <see cref="AmplitudeSpectrum"/>.
    /// </remarks>
    public static Vector<Complex> Forward(Vector<Complex> signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        CheckValues(signal.AsSpan(), nameof(signal));

        // a change of basis: basis vector k is the wave exp(2 * pi * i * k * t / n), for t = 0, 1, ..., n - 1
        // entry k is wave_k.InnerProduct(signal), which conjugates the wave and so gives the minus sign
        // working out each of the n entries like that takes n^2 products. Transform needs far fewer
        return Transform(signal);
    }

    /// <summary>
    /// Undoes <see cref="Forward(Vector{Complex})"/>: adds up $X_k$ of each wave $k$, and divides by $n$. Sample $t$ is
    /// $x_t = \tfrac{1}{n} \sum_k X_k e^{2\pi ikt / n}$.
    /// </summary>
    public static Vector<Complex> Inverse(Vector<Complex> transform)
    {
        ArgumentNullException.ThrowIfNull(transform);
        CheckValues(transform.AsSpan(), nameof(transform));

        return InverseTransform(transform);
    }

    /// <summary>
    /// The transform in two dimensions, for a grid of values at equal intervals, such as an image or a map of heights.
    /// For $m$ rows and $n$ columns, entry $(k, l)$ is $\sum_{s,t} x_{st} e^{-2\pi i (ks / m + lt / n)}$.
    /// </summary>
    /// <remarks>
    /// Wave $(k, l)$ repeats $k$ times down the grid and $l$ times across it. If neighbours are $d$ apart, its
    /// frequencies are $k / (md)$ and $l / (nd)$. Negative ones come last here too: row $k$ above $m / 2$ is wave
    /// $k - m$, and column $l$ above $n / 2$ is wave $l - n$.
    /// <para>
    /// For a real grid, write <c>Matrix&lt;Complex&gt;.Create(rows, columns, (s, t) => heights[s, t])</c>. Every ripple
    /// is then there twice: entry $(m - k, n - l)$ is the conjugate of entry $(k, l)$ (row $m$ means row 0, and column
    /// $n$ means column 0), and a ripple 3 high puts $\tfrac{3}{2} mn$ in each of the two.
    /// </para>
    /// </remarks>
    public static Matrix<Complex> Forward(Matrix<Complex> grid)
    {
        CheckGrid(grid, nameof(grid));

        return TransformRowsAndColumns(grid, Transform);
    }

    /// <summary>Undoes <see cref="Forward(Matrix{Complex})"/>, and divides by the number of entries.</summary>
    public static Matrix<Complex> Inverse(Matrix<Complex> transform)
    {
        CheckGrid(transform, nameof(transform));

        return TransformRowsAndColumns(transform, InverseTransform);
    }

    /// <summary>
    /// The amplitude spectrum: the frequencies in a real signal, from 0 to half the sample rate, and the amplitude of
    /// each. $3 \sin(2\pi \cdot 20 t)$ has 3 at 20 hertz. At frequency 0 it is the size of the mean.
    /// </summary>
    /// <remarks>
    /// The frequencies are $f_s / n$ apart, for a sample rate $f_s$. A wave between two of them spreads over its
    /// neighbours (spectral leakage), and its highest amplitude can be almost 40% too low. A window helps, but spreads
    /// every wave over a few frequencies. So the two highest amplitudes can be one wave: use Peaks of the result, which
    /// finds separate ones. Near 0 and half the sample rate, the Nyquist frequency, an amplitude can be far too low:
    /// within 1 frequency of them, 2 with Hann, or 5 with FlatTop. A wave that repeats only once can show half of its
    /// amplitude with Hann, and under a third with FlatTop, so use no window for it. Just below the Nyquist frequency
    /// FlatTop can also show almost twice the true one. A wave above that frequency shows up as a lower one (aliasing):
    /// at 100 samples per second, 70 hertz looks like 30.
    /// </remarks>
    public static Spectrum AmplitudeSpectrum(
        ReadOnlySpan<double> samples, double sampleRate, Window window = Window.None)
    {
        CheckValues(samples, nameof(samples));
        CheckPositive(sampleRate, nameof(sampleRate));

        // the mean is a wave with frequency 0, and a window would spread it over the lowest frequencies. Take it out
        // a wave that does not fit has part of a repeat left over, which moves the plain mean. The weights fade that
        // part out, so the plain mean would leave a constant behind, like a slow wave. Take out the weighted one
        var n = samples.Length;
        var mean = samples.Mean();
        var weights = Weights(window, n);
        var level = window == Window.None ? mean : WeightedMean(samples, weights, mean);
        var signal = new Vector<Complex>(n);
        for (var t = 0; t < n; t++)
        {
            signal[t] = weights[t] * (samples[t] - level);
        }

        var transform = Transform(signal);

        // cos(angle) = (exp(i * angle) + exp(-i * angle)) / 2, so a real wave is half wave k and half wave -k
        // the inner product of a wave with itself is n, or with a window the total of the weights, so an amplitude of 3
        // puts 3 / 2 * total in both of those entries. Read only the entries from 0 to n / 2, and double them
        var total = weights.Sum();
        var frequencies = new double[n / 2 + 1];
        var amplitudes = new double[n / 2 + 1];
        amplitudes[0] = Math.Abs(mean);
        for (var k = 1; k < amplitudes.Length; k++)
        {
            // wave n / 2 is the same in both directions, so it is not split in two
            var directions = 2 * k == n ? 1 : 2;

            frequencies[k] = k * sampleRate / n;
            amplitudes[k] = directions * transform[k].Magnitude / total;
        }

        return new Spectrum(frequencies, amplitudes);
    }

    /// <summary>sum_t(weight_t * sample_t) / sum_t(weight_t).</summary>
    private static double WeightedMean(ReadOnlySpan<double> samples, double[] weights, double mean)
    {
        // add up distances from the plain mean, because a total of large samples loses the digits of a small wave
        var distance = 0.0;
        for (var t = 0; t < samples.Length; t++)
        {
            distance += weights[t] * (samples[t] - mean);
        }

        return mean + distance / weights.Sum();
    }

    private static double[] Weights(Window window, int n)
    {
        // each window is a sum of a few cosines: weight_t = sum_j(c_j * cos(2 * pi * j * t / n))
        // so a wave that fits k times shows up only at k and its nearest neighbours
        // Hann is 0.5 - 0.5 * cos(2 * pi * t / n), which starts at 0 and is 1 in the middle
        // the numbers of the flat top were chosen to keep the peak level between two frequencies
        double[] coefficients = window switch
        {
            Window.None => [1],
            Window.Hann => [0.5, -0.5],
            Window.FlatTop => [0.21557895, -0.41663158, 0.277263158, -0.083578947, 0.006947368],
            _ => throw new ArgumentOutOfRangeException(nameof(window), window, "There is no such window")
        };

        var weights = new double[n];
        for (var t = 0; t < n; t++)
        {
            for (var j = 0; j < coefficients.Length; j++)
            {
                weights[t] += coefficients[j] * RootOfUnity((long)j * t, n).Real;
            }
        }

        return weights;
    }

    private static Vector<Complex> Transform(Vector<Complex> signal)
    {
        // 1 has no prime factors, and one sample is its own transform
        var n = signal.Length;
        if (n == 1) return Vector<Complex>.From(signal.AsSpan());

        var factors = WholeNumbers.PrimeFactors(n);
        if (factors.Any(prime => prime > LargestFactor)) return TransformByBluestein(signal);

        // the twiddle factors. Every wave is made of the same n roots of unity, so work them out once
        // multiplying by exp(-2 * pi * i / n) again and again would be quicker, but the rounding errors build up
        // with w = exp(-2 * pi * i / n), w^n = 1, so w^(n - k) = w^-k is the conjugate of w^k, and half are enough
        var twiddles = new Vector<Complex>(n);
        for (var k = 0; k <= n / 2; k++)
        {
            twiddles[k] = RootOfUnity(-k, n);
            twiddles[(n - k) % n] = Complex.Conjugate(twiddles[k]);
        }

        var result = new Vector<Complex>(n);
        TransformByCooleyTukey(signal.AsSpan(), step: 1, factors, twiddles.AsSpan(), result.AsWritableSpan());

        return result;
    }

    /// <summary>
    /// The Cooley-Tukey algorithm, for the entries 0, step, 2 * step, ... of a signal, as many as the result has room
    /// for. The factors are the primes that multiply to that number.
    /// </summary>
    private static void TransformByCooleyTukey(
        ReadOnlySpan<Complex> signal,
        int step,
        ReadOnlySpan<long> factors,
        ReadOnlySpan<Complex> twiddles,
        Span<Complex> result)
    {
        // deal the samples out into parts, like cards, and transform each part
        // 6 samples make 2 parts, with times 0, 2, 4 and 1, 3, 5
        var n = result.Length;
        var parts = (int)factors[0];
        var size = n / parts;
        for (var j = 0; j < parts; j++)
        {
            if (size == 1)
            {
                // one sample is its own transform
                result[j] = signal[j * step];
                continue;
            }

            var part = result.Slice(j * size, size);
            TransformByCooleyTukey(signal[(j * step)..], parts * step, factors[1..], twiddles, part);
        }

        // with w = exp(-2 * pi * i / n), and t = parts * s + j for the samples of part j,
        // result_k = sum_t(w^(k * t) * signal_t)
        //          = sum_j(w^(k * j) * sum_s(w^(parts * k * s) * signal_{parts * s + j}))
        //          = sum_j(w^(k * j) * part_j[k])
        // since w^parts = exp(-2 * pi * i / size), the sum over s is the transform of part j. It repeats after size
        // if n is a prime, each part is one sample, and this is the definition itself
        if (parts == 2)
        {
            // the butterfly: w^(n / 2) = -1, so entries k and k + n / 2 differ only in the sign of odd, and share one
            // product
            // halving n = 2^m down to 1 takes m = log2(n) rounds, with n / 2 products in each
            for (var k = 0; k < size; k++)
            {
                var even = result[k];
                var odd = twiddles[k * step] * result[k + size];
                result[k] = even + odd;
                result[k + size] = even - odd;
            }

            return;
        }

        Span<Complex> values = stackalloc Complex[parts];
        for (var first = 0; first < size; first++)
        {
            // entries first, first + size, ... of the result need the same values, and then take their places
            for (var j = 0; j < parts; j++)
            {
                values[j] = result[first + j * size];
            }

            for (var k = first; k < n; k += size)
            {
                // w^(k * j), which is 1 for j = 0, and w^n = 1
                var sum = values[0];
                for (var j = 1; j < parts; j++)
                {
                    sum += twiddles[(int)((long)k * j % n) * step] * values[j];
                }

                result[k] = sum;
            }
        }
    }

    /// <summary>Bluestein's algorithm, which replaces an awkward length by a power of 2.</summary>
    private static Vector<Complex> TransformByBluestein(Vector<Complex> signal)
    {
        // k * t = (k^2 + t^2 - (k - t)^2) / 2, so with chirp_t = exp(-pi * i * t^2 / n) the definition becomes
        // result_k = chirp_k * sum_t(chirp_t * signal_t * conjugate(chirp_{k - t}))
        var n = signal.Length;
        var chirp = Vector<Complex>.Create(n, t => RootOfUnity(-(long)t * t, 2L * n));

        // sum_t(a_t * b_{k - t}) is a convolution, and the convolution theorem makes it a product of transforms,
        // because every root of unity w has w^(k * s) * w^(k * t) = w^(k * (s + t))
        // k - t goes from -(n - 1) to n - 1, and negative places are counted back from the end
        // so pad with zeros to at least 2n - 1 places, or the two ends overlap
        var length = (int)BitOperations.RoundUpToPowerOf2((uint)(2 * n - 1));
        var a = new Vector<Complex>(length);
        var b = new Vector<Complex>(length);
        for (var t = 0; t < n; t++)
        {
            a[t] = chirp[t] * signal[t];
            b[t] = Complex.Conjugate(chirp[t]);
            b[(length - t) % length] = b[t];
        }

        var convolution = InverseTransform(Transform(a).PointwiseMultiply(Transform(b)));

        return Vector<Complex>.Create(n, k => chirp[k] * convolution[k]);
    }

    private static Vector<Complex> InverseTransform(Vector<Complex> transform)
    {
        // the waves are orthogonal with a squared norm of n, so signal = sum_k(transform_k * wave_k) / n
        // signal_t = sum_k(transform_k * exp(2 * pi * i * k * t / n)) / n is the forward sum without its minus sign
        // so entry t is entry -t of a forward transform, which is entry n - t
        var n = transform.Length;
        var backwards = Transform(transform);

        return Vector<Complex>.Create(n, t => backwards[(n - t) % n] / n);
    }

    /// <summary>For waves on a grid that are one wave down the rows times one along the columns.</summary>
    internal static Matrix<T> TransformRowsAndColumns<T>(Matrix<T> grid, Func<Vector<T>, Vector<T>> transform)
        where T : System.Numerics.INumberBase<T>
    {
        // exp(a + b) = exp(a) * exp(b), so the double sum is one along each row s, and then one down each column:
        // entry (k, l) = sum_s(exp(-2 * pi * i * k * s / Rows) * row_s[l]), where
        // row_s[l] = sum_t(exp(-2 * pi * i * l * t / Columns) * grid[s, t])
        return TransformRows(TransformRows(grid).Transpose()).Transpose();

        Matrix<T> TransformRows(Matrix<T> matrix)
        {
            var result = new Matrix<T>(matrix.Rows, matrix.Columns);
            for (var i = 0; i < matrix.Rows; i++)
            {
                transform(Vector<T>.From(matrix.Row(i))).AsSpan().CopyTo(result.WritableRow(i));
            }

            return result;
        }
    }

    internal static void CheckGrid<T>(Matrix<T> grid, string name) where T : System.Numerics.INumberBase<T>
    {
        ArgumentNullException.ThrowIfNull(grid, name);
        if (grid.Rows == 0 || grid.Columns == 0) throw new ArgumentException("At least one value is required", name);
        CheckFinite(grid, name);
    }

    /// <summary>The root of unity exp(2 * pi * i * part / whole), a point on the unit circle.</summary>
    internal static Complex RootOfUnity(long part, long whole)
    {
        // take out the full turns first, because the sine of a large angle loses digits
        // SinCosPi(x) is the sine and cosine of pi * x, and is exact at each quarter turn
        var (sin, cos) = double.SinCosPi(2.0 * (part % whole) / whole);

        return new Complex(cos, sin);
    }
}
