using Covary.Numerics.Algebra;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Signals;

/// <summary>
/// Savitzky-Golay smoothing: fits a polynomial, a parabola unless you say otherwise, to each sample and its neighbours
/// by least squares, and takes its height or its derivative there. It flattens peaks less than a moving average does.
/// To choose by frequency, use <see cref="Filter"/>.
/// </summary>
/// <remarks>
/// Near an end, where there are no neighbours on one side, the values come from the curve of the first or the last
/// window. They are less certain, and those at the very ends the least.
/// <para>
/// A longer window removes more noise, and flattens narrow peaks more. A higher degree keeps more of both.
/// </para>
/// </remarks>
public static class SavitzkyGolay
{
    /// <summary>The height of the fitted curve at each sample.</summary>
    /// <param name="samples">Taken at equal intervals, and at least as many as window.</param>
    /// <param name="window">How many samples to fit each curve to: an odd number, half of them on each side.</param>
    /// <param name="degree">3 fits cubics in place of parabolas, and so on up to 20. It must be below window.</param>
    public static double[] Smooth(ReadOnlySpan<double> samples, int window, int degree = 2) =>
        FitEach(samples, window, degree, (curve, place) => curve.At(place));

    /// <summary>The derivative of the fitted curve at each sample, such as speeds from positions.</summary>
    /// <param name="samples">Taken at equal intervals, and at least as many as window.</param>
    /// <param name="sampleRate">Samples per second, for a derivative per second. Any other unit is fine too.</param>
    /// <param name="window">How many samples to fit each curve to: an odd number, half of them on each side.</param>
    /// <param name="degree">3 fits cubics in place of parabolas, and so on up to 20. It must be below window.</param>
    public static double[] Derivative(
        ReadOnlySpan<double> samples, double sampleRate, int window, int degree = 2)
    {
        CheckPositive(sampleRate, nameof(sampleRate));

        return FitEach(samples, window, degree, (curve, place) => sampleRate * curve.Derivative().At(place));
    }

    /// <summary>Fits every window, and reads the answer at the place of its sample, counted from the middle.</summary>
    private static double[] FitEach(
        ReadOnlySpan<double> samples, int window, int degree, Func<Polynomial, double, double> read)
    {
        CheckValues(samples, nameof(samples));
        CheckWindow(samples, window, degree);

        // the columns are 1, j, j^2, ... for the places j = -2, -1, 0, 1, 2 of a window of 5. They are the same for all
        //
        // in the middle, every height is the same weighted mean of its samples. For a parabola and a window of 5 it is
        // (-3 * y_-2 + 12 * y_-1 + 17 * y_0 + 12 * y_1 - 3 * y_2) / 35
        var middle = window / 2;
        var qr = Qr<double>.Factorize(
            Matrix<double>.Create(window, degree + 1, (i, power) => Math.Pow(i - middle, power)));

        var answers = new double[samples.Length];
        for (var t = 0; t < answers.Length; t++)
        {
            var start = Math.Clamp(t - middle, 0, samples.Length - window);
            var curve = new Polynomial(qr.SolveOnce(samples.Slice(start, window)).AsSpan());
            answers[t] = read(curve, t - start - middle);
        }

        return answers;
    }

    private static void CheckWindow(ReadOnlySpan<double> samples, int window, int degree)
    {
        // high powers of the places are nearly alike. At 20, a derivative at an end keeps about 9 digits
        ArgumentOutOfRangeException.ThrowIfLessThan(degree, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(degree, 20);

        if (window <= degree || window % 2 == 0)
            throw new ArgumentOutOfRangeException(
                nameof(window), window, $"{nameof(window)} must be odd, and above the degree, {degree}");
        if (samples.Length < window)
            throw new ArgumentException(
                $"A window of {window} needs at least {window} samples, but there are {samples.Length}",
                nameof(samples));
    }
}
