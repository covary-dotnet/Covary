using Covary.Numerics.Statistics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Signals;

/// <summary>
/// A windowed-sinc filter: keeps the slow waves of a signal (low pass) or the fast ones (high pass), such as to take
/// hiss or a drift out of a recording. You choose by frequency. For a moving average, use <see cref="Convolution"/>.
/// </summary>
/// <remarks>
/// A wave that comes through keeps its height and has no delay, as each value uses the samples on both sides of it.
/// So it is for a whole recording, and not for a live stream, which <see cref="Butterworth"/> can filter. For the waves
/// between two frequencies (band pass), use HighPass on the result of LowPass.
/// <para>
/// Beyond its ends the signal counts as mirrored, which puts a corner into a drift. Within about <c>1 / width</c> of an
/// end a large drift can leave errors larger than the waves. So subtract a line first: filter the Residuals of a
/// <see cref="Regression.LinearRegression"/>.
/// </para>
/// </remarks>
public static class Filter
{
    /// <summary>
    /// Keeps the waves below the cutoff, and the mean. A wave at the cutoff itself keeps half of its amplitude.
    /// </summary>
    /// <param name="samples">Taken at equal intervals.</param>
    /// <param name="sampleRate">Samples per second, for a cutoff in hertz. Per day is fine too, for both.</param>
    /// <param name="cutoff">Below half the sample rate, the Nyquist frequency.</param>
    /// <param name="width">
    /// Over this many hertz around the cutoff, the share that comes through falls from 1 to 0, to within 2%. By default
    /// it is half of the cutoff, so 40 keeps up to 30 and removes from 50. Close to half the sample rate that does not
    /// fit, and it is the widest that does. A smaller one needs a longer recording.
    /// </param>
    public static double[] LowPass(
        ReadOnlySpan<double> samples, double sampleRate, double cutoff, double? width = null)
    {
        CheckValues(samples, nameof(samples));
        CheckCutoff(cutoff, sampleRate, nameof(cutoff));

        // the fall lies between 0 and half the sample rate, with the cutoff in its middle
        var widest = 2 * Math.Min(cutoff, sampleRate / 2 - cutoff);
        var reach = Reach(samples, sampleRate, width ?? Math.Min(cutoff / 2, widest), widest);
        var weights = Weights(cutoff / sampleRate, reach);

        // filter the distances from the mean, so a constant comes back exactly
        var mean = samples.Mean();
        var last = samples.Length - 1;
        var mirrored = new double[samples.Length + 2 * reach];
        for (var i = 0; i < mirrored.Length; i++)
        {
            // samples 2, 1, 0, 1, 2, ... at the start, and ..., last - 1, last, last - 1 at the end
            var t = Math.Abs(i - reach);
            mirrored[i] = samples[t <= last ? t : 2 * last - t] - mean;
        }

        var smooth = Convolution.ByFourierTransform(mirrored, weights)[(2 * reach)..^(2 * reach)];
        for (var t = 0; t < smooth.Length; t++)
        {
            smooth[t] += mean;
        }

        return smooth;
    }

    /// <summary>
    /// Keeps the waves above the cutoff, and removes the mean: the samples minus their <see cref="LowPass"/>.
    /// </summary>
    /// <inheritdoc cref="LowPass" path="/param"/>
    public static double[] HighPass(
        ReadOnlySpan<double> samples, double sampleRate, double cutoff, double? width = null)
    {
        var fast = LowPass(samples, sampleRate, cutoff, width);
        for (var t = 0; t < fast.Length; t++)
        {
            fast[t] = samples[t] - fast[t];
        }

        return fast;
    }

    /// <summary>How many samples on each side a value needs.</summary>
    private static int Reach(ReadOnlySpan<double> samples, double sampleRate, double width, double widest)
    {
        CheckPositive(width, nameof(width));
        if (width > widest)
            throw new ArgumentOutOfRangeException(
                nameof(width), width,
                $"{nameof(width)} must be at most {widest}, to fit between 0 and half the sample rate");

        // with a Hann window the share falls over 3.2 * sampleRate / (number of weights), to where about 1% is left
        var reach = Math.Ceiling(1.6 * sampleRate / width);
        if (reach >= samples.Length)
            throw new ArgumentException(
                $"A width of {width} needs more than {reach} samples, but there are {samples.Length}. Use a larger " +
                $"width, up to {widest} here, which needs more than {Math.Ceiling(1.6 * sampleRate / widest)}, or a " +
                "longer recording",
                nameof(samples));

        return (int)reach;
    }

    /// <summary>A windowed sinc, for a cutoff in waves per sample.</summary>
    private static double[] Weights(double cutoff, int reach)
    {
        // the ideal filter keeps 1 of each frequency from -cutoff to cutoff, and 0 of the rest. Transform that back:
        // weight_j = the integral of exp(2 * pi * i * f * j) over f from -cutoff to cutoff
        //          = sin(2 * pi * cutoff * j) / (pi * j)
        // this sinc never ends, and cutting it off leaves ripples of 9% (Gibbs). A Hann window fades it out instead
        var weights = new double[2 * reach + 1];
        for (var i = 0; i < weights.Length; i++)
        {
            var j = i - reach;
            var sinc = j == 0 ? 2 * cutoff : double.SinPi(2 * cutoff * j) / (Math.PI * j);
            weights[i] = sinc * (0.5 + 0.5 * double.CosPi(j / (reach + 1.0)));
        }

        // they add up to almost 1. Make it 1, so a slow wave keeps its height
        var total = weights.Sum();
        for (var i = 0; i < weights.Length; i++)
        {
            weights[i] /= total;
        }

        return weights;
    }
}
