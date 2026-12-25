using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

public class SpectrumRules
{
    [Fact]
    public void AmplitudeSpectrum_WhenWavesFitAndStandApart_ShowsEachAmplitude() =>
        Property.ForAll(
            Generate.Tuple(Generate.Between(1, 9), Generate.Between(0, 23)).Array(1, 6),
            Generate.Tuple(Generate.Between(0, 60), Generate.Enum<Window>()),
            Generate.Tuple(HardNumbers.Offset, HardNumbers.Unit, Generate.Between(0, 9)),
            (waves, settings, sizes) =>
            {
                var ((room, window), (level, unit, fastest)) = (settings, sizes);

                // the widest window spreads a wave over 4 frequencies on each side. So with 5 between two waves, and
                // between a wave and either end, each of them has its own place to itself
                var n = 10 * waves.Length + 10 + room;
                Property.Cover(n % 2 == 1, 30, "an odd length");

                // the wave at half the sample rate has only two samples in each repeat, here its top and its bottom
                if (n % 2 == 1) fastest = 0;
                Property.Cover(fastest > 0, 30, "a wave at half the sample rate");
                Property.Cover(Math.Abs(level) >= 1e6, 15, "small beside large");
                var samples = new double[n];
                for (var t = 0; t < n; t++)
                {
                    samples[t] = unit * (level + (t % 2 == 0 ? fastest : -fastest) + waves.Index().Sum(wave =>
                    {
                        var (i, (amplitude, start)) = wave;
                        return amplitude * double.CosPi(2.0 * (5 * (i + 1) * t % n) / n + start / 12.0);
                    }));
                }

                var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100 * unit, window);

                Assert.Equal(n / 2 + 1, spectrum.Frequencies.Length);
                var tolerance = unit * (1e-13 + 1e-15 * Math.Abs(level));
                Assert.Equal(unit * Math.Abs(level), spectrum.Amplitudes[0], tolerance);
                foreach (var (i, (amplitude, _)) in waves.Index())
                {
                    var k = 5 * (i + 1);
                    Assert.Equal(k * 100.0 / n, spectrum.Frequencies[k] / unit, 1e-12);
                    Assert.Equal(unit * amplitude, spectrum.Amplitudes[k], tolerance);
                }

                if (n % 2 == 0) Assert.Equal(unit * fastest, spectrum.Amplitudes[^1], tolerance);

                // without a window, a wave that fits leaves nothing anywhere else
                if (window != Window.None) return;
                for (var k = 1; 2 * k < n; k++)
                {
                    if (k % 5 != 0 || k > 5 * waves.Length) Assert.InRange(spectrum.Amplitudes[k], 0, tolerance);
                }
            }).CheckOn(200);
}
