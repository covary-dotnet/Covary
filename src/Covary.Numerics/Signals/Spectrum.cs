namespace Covary.Numerics.Signals;

/// <summary>
/// The amplitude spectrum of a real signal: <c>Amplitudes[k]</c> belongs to the wave at <c>Frequencies[k]</c>.
/// </summary>
public sealed class Spectrum
{
    private readonly double[] _frequencies;
    private readonly double[] _amplitudes;

    internal Spectrum(double[] frequencies, double[] amplitudes)
    {
        _frequencies = frequencies;
        _amplitudes = amplitudes;

        // copies, because the caller may change them
        Frequencies = frequencies[..];
        Amplitudes = amplitudes[..];
    }

    /// <summary>From 0 to half the sample rate. For an odd number of samples, the last one is just below it.</summary>
    public double[] Frequencies { get; }

    /// <summary>In the units of the samples, and never negative.</summary>
    public double[] Amplitudes { get; }

    /// <summary>
    /// The highest peaks, with the highest first, and fewer than count if there are not so many. A peak is an amplitude
    /// above both of its neighbours, and above what can be rounding: $10^{-14}$ of the largest wave and
    /// $2 \times 10^{-15}$ of the mean. The mean, at frequency 0, is not one.
    /// </summary>
    /// <remarks>
    /// Noise makes low peaks everywhere, and without a window higher ones beside a wave, up to about a fifth of it. A
    /// trend gives one near frequency 0, so subtract it first. Use Window.Hann, and compare the amplitudes before you
    /// call a peak a wave.
    /// <para>
    /// A wave can be $1 / (2T)$ away from its peak, for a recording of length $T$. Two waves less than $3 / T$ apart,
    /// or $6 / T$ with FlatTop, can be one peak. Only a longer recording helps.
    /// </para>
    /// </remarks>
    public (double Frequency, double Amplitude)[] Peaks(int count)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);

        // where there is no wave, the transform leaves rounding of at most about 1e-15 of the largest wave
        // the samples are rounded too, by about 1e-16 of the mean, or a few times that if they were worked out in steps
        var largestWave = _amplitudes.Skip(1).DefaultIfEmpty().Max();
        var smallest = Math.Max(1e-14 * largestWave, 2e-15 * _amplitudes[0]);

        // frequency 0 is the mean and not a wave, so begin at 1
        // a wave halfway between two frequencies can make both equal. Count the first of them, if what follows is lower
        // nothing follows the last one, and FirstOrDefault gives 0 there
        return Enumerable.Range(1, _amplitudes.Length - 1)
            .Where(k => _amplitudes[k] > smallest
                        && (k == 1 || _amplitudes[k] > _amplitudes[k - 1])
                        && _amplitudes.Skip(k + 1).FirstOrDefault(next => next != _amplitudes[k]) < _amplitudes[k])
            .OrderByDescending(k => _amplitudes[k])
            .Take(count)
            .Select(k => (_frequencies[k], _amplitudes[k]))
            .ToArray();
    }
}
