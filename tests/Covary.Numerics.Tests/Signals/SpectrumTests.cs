using Covary.Numerics.Distributions;
using Covary.Numerics.Signals;

namespace Covary.Numerics.Tests.Signals;

public class SpectrumTests
{
    [Theory]
    [InlineData(Window.None)]
    [InlineData(Window.Hann)]
    public void Peaks_WhenTwoWavesHaveNoise_FindsBoth(Window window)
    {
        // 50 hertz lies between two of the frequencies, which are 1000 / 1024 apart, so it takes the two highest places
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 0.3);
        var samples = Sample(1024, sampleRate: 1000, time =>
            2 * Math.Sin(2 * Math.PI * 50 * time) + 0.5 * Math.Sin(2 * Math.PI * 120 * time) + noise.Sample(random));
        var spectrum = FourierTransform.AmplitudeSpectrum(samples, 1000, window);

        var peaks = spectrum.Peaks(2);

        Assert.Equal(2, peaks.Length);
        Assert.InRange(peaks[0].Frequency, 49.5, 50.5);
        Assert.InRange(peaks[1].Frequency, 119.5, 120.5);
        Assert.InRange(peaks[0].Amplitude, 1.6, 2.1);
        Assert.InRange(peaks[1].Amplitude, 0.4, 0.55);
        Assert.InRange(spectrum.Frequencies[SecondHighest(spectrum)], 49, 51);
    }

    [Fact]
    public void Peaks_WhenCountIsMoreThanThereAre_GivesOnlyTheWaves()
    {
        // each wave fits a whole number of times, so there is only rounding elsewhere. The mean of 10 is not a wave,
        // and does not hide the slowest one beside it
        var samples = Sample(200, sampleRate: 100, time =>
            10 + 0.5 * Math.Sin(2 * Math.PI * 0.5 * time) + 3 * Math.Cos(2 * Math.PI * 12 * time));

        var peaks = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100).Peaks(5);

        Assert.Equal([12, 0.5], peaks.Select(peak => peak.Frequency));
        Assert.Equal(3, peaks[0].Amplitude, 1e-13);
        Assert.Equal(0.5, peaks[1].Amplitude, 1e-13);
    }

    [Fact]
    public void Peaks_AtHalfTheSampleRate_FindsAWave()
    {
        var peaks = FourierTransform.AmplitudeSpectrum([3, -3, 3, -3, 3, -3, 3, -3], sampleRate: 100).Peaks(2);

        var (frequency, amplitude) = Assert.Single(peaks);
        Assert.Equal(50, frequency);
        Assert.Equal(3, amplitude, 1e-14);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(10)]
    public void Peaks_WhenThereIsNoWave_GivesNone(int count) =>
        Assert.Empty(FourierTransform.AmplitudeSpectrum(Sample(count, 1, _ => 0.1), sampleRate: 1).Peaks(3));

    [Theory]
    [InlineData(0, 1, 0.25)] // the last amplitude is 0.125
    [InlineData(0.125, 1, 0.25)] // 0.25, so all four are equal
    [InlineData(1, 4, 1.125)] // 1.125, and equal amplitudes on the way up are not a peak
    public void Peaks_WhenNeighboursAreEqual_GivesTheFirstIfTheRestIsLower(
        double wave, double frequency, double amplitude)
    {
        // rounding decides which of two is higher in most signals. A 1 and then seven zeros has a wave of 0.25 at 1, 2
        // and 3, and one of 0.125 at 4, exactly. A wave at half the sample rate changes only the last of them
        double[] samples = [1 + wave, -wave, wave, -wave, wave, -wave, wave, -wave];

        var peaks = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 8).Peaks(3);

        Assert.Equal([(frequency, amplitude)], peaks);
    }

    [Fact]
    public void Peaks_WhenEqualNeighboursComeAfterALowerOne_GivesTheFirstOfThem()
    {
        // the 1 and seven zeros of the test above, less the wave at 2, and with the one at 4 as high as at 1 and 3
        double[] samples = [0.875, -0.125, 0.375, -0.125, -0.125, -0.125, 0.375, -0.125];

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 8);

        Assert.Equal([0.125, 0.25, 0, 0.25, 0.25], spectrum.Amplitudes);
        Assert.Equal([(1, 0.25), (3, 0.25)], spectrum.Peaks(3));
    }

    [Fact]
    public void Peaks_WhenTheCallerChangesTheSpectrum_StayTheSame()
    {
        var samples = Sample(200, sampleRate: 100, time =>
            Math.Sin(2 * Math.PI * 5 * time) + 0.1 * Math.Sin(2 * Math.PI * 30 * time));
        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100);

        // decibels are 0 or less here, and the frequencies become waves per minute
        for (var k = 0; k < spectrum.Amplitudes.Length; k++)
        {
            spectrum.Amplitudes[k] = 20 * Math.Log10(spectrum.Amplitudes[k]);
            spectrum.Frequencies[k] *= 60;
        }

        var peaks = spectrum.Peaks(2);

        Assert.Equal([5, 30], peaks.Select(peak => peak.Frequency));
        Assert.Equal(1, peaks[0].Amplitude, 1e-13);
        Assert.Equal(0.1, peaks[1].Amplitude, 1e-13);
    }

    [Fact]
    public void Peaks_WhenTheMeanIsHuge_StillFindsASmallWave()
    {
        // doubles near 10,000,000 are 2e-9 apart, so the wave is still in the samples
        var samples = Sample(200, sampleRate: 100, time => 1e7 + 1e-6 * Math.Sin(2 * Math.PI * 12 * time));

        var (frequency, amplitude) = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100).Peaks(1)[0];

        Assert.Equal(12, frequency);
        Assert.Equal(1e-6, amplitude, 1e-9);
    }

    [Theory]
    [InlineData(Window.None)]
    [InlineData(Window.Hann)]
    public void Peaks_WhenOneWaveFitsAroundAnyMean_GivesOnlyThatWave(Window window)
    {
        // rounding moves a sample by up to half a gap between doubles, so an amplitude 2 / n * |sum_t(...)| by up to a
        // gap. The means are from a thousandth of the wave to 2e14 times it, where the wave is only a few gaps high
        var random = new Random(1);
        for (var i = 0; i < 300; i++)
        {
            var n = random.Next(10, 100);
            var repeats = random.Next(1, n / 2 - 1);
            var mean = Math.Pow(10, -3 + 17.3 * random.NextDouble()) * (i % 2 == 0 ? 1 : -1);
            var samples = Sample(n, sampleRate: 1, t => mean + Math.Sin(2 * Math.PI * (repeats * t % n) / n));

            var peaks = FourierTransform.AmplitudeSpectrum(samples, sampleRate: n, window).Peaks(5);

            var (frequency, amplitude) = Assert.Single(peaks);
            Assert.Equal(repeats, frequency, 1e-10);
            Assert.Equal(1, amplitude, 1e-13 + Math.BitIncrement(Math.Abs(mean)) - Math.Abs(mean));
        }
    }

    [Theory]
    [InlineData(Window.None)]
    [InlineData(Window.Hann)]
    [InlineData(Window.FlatTop)]
    public void Peaks_WhenAConstantHasRoundingErrors_GivesNone(Window window)
    {
        // a constant that was worked out in a few steps is often one double too high or too low
        var random = new Random(1);
        for (var i = 0; i < 200; i++)
        {
            var constant = Math.Pow(10, random.Next(-5, 16)) * (0.5 + random.NextDouble());
            var samples = Sample(random.Next(2, 400), sampleRate: 1, _ => random.Next(3) switch
            {
                0 => Math.BitDecrement(constant),
                1 => constant,
                _ => Math.BitIncrement(constant)
            });

            Assert.Empty(FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1, window).Peaks(3));
        }
    }

    [Theory]
    [InlineData(1, 0, 8, false)] // 1.8e-15 of the mean can be rounding
    [InlineData(1, 0, 10, true)] // 2.2e-15 cannot
    [InlineData(0, 1, 40, false)] // 8.9e-15 of the largest wave can
    [InlineData(0, 1, 50, true)] // 1.1e-14 cannot
    [InlineData(4, 1, 60, true)] // 1.3e-14 is above both limits, though not above their sum
    public void Peaks_WhenAWaveIsCloseToRounding_DependsOnTheMeanAndTheLargestWave(
        double mean, double largest, int gaps, bool isPeak)
    {
        // the small wave, at half the sample rate, is a few gaps of 2^-52 high, so every sample is exact
        var small = gaps * Math.Pow(2, -52);
        double[] samples = [mean + largest + small, mean - small, mean - largest + small, mean - small];

        var peaks = FourierTransform.AmplitudeSpectrum([.. samples, .. samples], sampleRate: 8).Peaks(3);

        Assert.Equal(isPeak, peaks.Contains((4, small)));
        Assert.Equal(largest > 0, peaks.Contains((2, largest)));
    }

    [Fact]
    public void Peaks_WhenThereIsOnlyNoise_GivesLowPeaks()
    {
        // noise of variance v is spread over n / 2 waves, whose amplitudes are about 2 * root(v / n) = 0.06
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 1);
        var samples = Sample(1024, sampleRate: 1000, _ => noise.Sample(random));

        var peaks = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000).Peaks(3);

        Assert.Equal(3, peaks.Length);
        Assert.All(peaks, peak => Assert.InRange(peak.Amplitude, 0.06, 0.25));
    }

    [Fact]
    public void Peaks_WhenASmallWaveIsBesideALargeOne_NeedAWindow()
    {
        // the large wave repeats 200.5 times and leaks, and the small one repeats 250 times
        var samples = Sample(1000, sampleRate: 1000, time =>
            Math.Sin(2 * Math.PI * 200.5 * time) + 0.001 * Math.Sin(2 * Math.PI * 250 * time));

        var plain = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000).Peaks(10);
        var hann = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000, Window.Hann).Peaks(2);

        Assert.DoesNotContain(plain, peak => peak.Frequency == 250);
        Assert.Equal(250, hann[1].Frequency);
        Assert.Equal(0.001, hann[1].Amplitude, 1e-5);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Peaks_WhenCountIsNotPositive_ThrowsArgumentOutOfRangeException(int count) =>
        Assert.Throws<ArgumentOutOfRangeException>(
            "count", () => FourierTransform.AmplitudeSpectrum([1, 2], sampleRate: 1).Peaks(count));

    private static double[] Sample(int count, double sampleRate, Func<double, double> signal) =>
        [.. Enumerable.Range(0, count).Select(t => signal(t / sampleRate))];

    private static int SecondHighest(Spectrum spectrum) =>
        Enumerable.Range(0, spectrum.Amplitudes.Length).OrderByDescending(k => spectrum.Amplitudes[k]).ElementAt(1);
}
