using Covary.Numerics.Signals;

namespace Covary.Numerics.Tests.Signals;

/// <summary>Signals of any length and mean, and both sides of what each method accepts.</summary>
public class SignalLimitsTests
{
    // a power of 2 only changes the exponent of a double, so a signal in these units has the same rounding
    private static readonly double[] Units = [Math.Pow(2, -20), 1, Math.Pow(2, 20)];

    [Theory]
    [InlineData(64)]
    [InlineData(97)]
    [InlineData(175)] // the largest number of parts that is split directly
    [InlineData(179)] // a prime above that, for Bluestein's algorithm
    [InlineData(362)]
    [InlineData(997)]
    [InlineData(1009)]
    public void Peaks_WhenTwoWavesFitAnyLength_GivesThoseTwoAndNoOther(int n)
    {
        var (slow, fast) = (n / 10, n / 3);
        foreach (var unit in Units)
            foreach (var mean in new[] { 0, 1, 1e6, 1e9 })
                foreach (var window in Enum.GetValues<Window>())
                {
                    // the angle is reduced in whole numbers, so that the samples are right to the last digit
                    double Wave(int k, int t) => double.CosPi(2.0 * (k * t % n) / n);
                    double[] samples =
                        [
                            .. Enumerable.Range(0, n)
                                .Select(t => unit * (mean + 3 * Wave(slow, t) + 0.001 * Wave(fast, t)))
                        ];

                    var peaks = FourierTransform.AmplitudeSpectrum(samples, sampleRate: n, window).Peaks(5);

                    Assert.Equal([slow, fast], peaks.Select(peak => Math.Round(peak.Frequency, 9)));
                    Assert.Equal(3, peaks[0].Amplitude / unit, 1e-12 + 3e-16 * mean);
                    Assert.Equal(0.001, peaks[1].Amplitude / unit, 1e-12 + 3e-16 * mean);
                }
    }

    [Fact]
    public void CrossCorrelation_WhenASignalHardlyVaries_NeedsMoreThanRounding()
    {
        foreach (var unit in Units)
        {
            // 1 and a few gaps of 2^-52 more: a deviation of 0.43 of that. Up to 1e-15 of the mean can be rounding
            double Sample(int gaps) => unit * (1 + gaps * Math.Pow(2, -52));
            double[] Pulse(int gaps, int at) =>
                [.. Enumerable.Range(0, 8).Select(t => Sample(t == at || t == at + 2 ? gaps : 0))];

            Assert.Equal(3, CrossCorrelation.Between(Pulse(20, 4), Pulse(20, 1)).Delay);

            var error = Assert.Throws<CalculationException>(() => CrossCorrelation.Between(Pulse(4, 4), Pulse(20, 1)));
            Assert.StartsWith("signal does not vary", error.Message);
        }
    }

    [Theory]
    [InlineData(1e-6)]
    [InlineData(1)]
    [InlineData(1e6)]
    public void Filters_WhenAFrequencyIsJustInsideItsLimit_AcceptIt(double sampleRate)
    {
        // a constant comes through a low pass as it is, so the answer is known for every setting
        double[] constant = [.. Enumerable.Repeat(5.0, 100)];
        var (inside, half) = (0.4999 * sampleRate, 0.5 * sampleRate);

        Assert.Equal(5, Butterworth.LowPass(2, sampleRate, inside).Next(5), 1e-12);
        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Butterworth.LowPass(2, sampleRate, half));
        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Filter.LowPass(constant, sampleRate, half));

        // the fall of a cutoff at 0.1 fits between 0 and 0.2, and needs 1.6 / 0.19 = 8.4 samples on each side
        double[] LowPass(int samples, double width) =>
            Filter.LowPass(constant.AsSpan(0, samples), sampleRate, 0.1 * sampleRate, width * sampleRate);

        Assert.All(LowPass(10, 0.19), v => Assert.Equal(5, v, 1e-12));
        Assert.Throws<ArgumentException>("samples", () => LowPass(9, 0.19));
        Assert.All(LowPass(10, 0.1999), v => Assert.Equal(5, v, 1e-12));
        Assert.Throws<ArgumentOutOfRangeException>("width", () => LowPass(10, 0.2001));
    }

    [Theory]
    [InlineData(1, 5)]
    [InlineData(2, 5)]
    [InlineData(5, 21)]
    [InlineData(12, 101)]
    [InlineData(20, 21)]
    [InlineData(20, 201)]
    public void SavitzkyGolay_WhenSamplesLieOnAPolynomial_GivesItAndItsDerivative(int degree, int window)
    {
        // cos(degree * acos(x)) is a Chebyshev polynomial, with values from -1 to 1 and a derivative up to degree^2
        var n = window + 20;
        double[] x = [.. Enumerable.Range(0, n).Select(t => 2.0 * t / (n - 1) - 1)];
        double[] samples = [.. x.Select(v => 1000 + Math.Cos(degree * Math.Acos(v)))];

        var smooth = SavitzkyGolay.Smooth(samples, window, degree);
        var slopes = SavitzkyGolay.Derivative(samples, (n - 1) / 2.0, window, degree);

        for (var t = 1; t < n - 1; t++)
        {
            var angle = Math.Acos(x[t]);
            Assert.Equal(samples[t], smooth[t], 1e-9);
            Assert.Equal(degree * Math.Sin(degree * angle) / Math.Sin(angle), slopes[t], 1e-5 * degree * degree);
        }
    }
}
