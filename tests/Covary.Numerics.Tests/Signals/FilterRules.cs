using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

/// <summary>
/// A filter keeps a share of each wave, and the share is known. The frequencies here are in waves per sample, so they
/// go from 0 to 1/2.
/// </summary>
public class FilterRules
{
    private enum Pass { Low, High, Band }

    private static Generator<int> Percent { get; } = Generate.Between(0, 100);

    [Fact]
    public void LowPassAndHighPass_ForAWaveThatFitsItsMirror_KeepTheShareThatTheyPromise() =>
        Property.ForAll(
            Generate.Tuple(Generate.Between(20, 400), Percent),
            Generate.Tuple(Percent, Percent),
            Generate.Tuple(HardNumbers.Offset, HardNumbers.Unit),
            (drawnWave, drawnCutoff, sizes) =>
            {
                var ((n, wavePercent), (cutoffPercent, widthPercent)) = (drawnWave, drawnCutoff);
                var (level, rate) = sizes;

                // cos(pi * k * t / (n - 1)) is flat at the first and the last sample, so its mirror image goes on as
                // the same wave, and there are no ends
                var last = n - 1;
                var k = wavePercent * last / 100;
                var frequency = k / (2.0 * last);

                // a recording of n samples is long enough for a width of 1.6 / (n - 1)
                var narrowest = 1.61 / last;
                var cutoff = double.Lerp(0.51 * narrowest, 0.5 - 0.51 * narrowest, cutoffPercent / 100.0);
                var widest = 2 * Math.Min(cutoff, 0.5 - cutoff);
                var width = double.Lerp(narrowest, widest, 0.99 * widthPercent / 100);

                double[] wave = [.. Enumerable.Range(0, n).Select(t => double.CosPi(k * t % (2.0 * last) / last))];
                double[] samples = [.. wave.Select(value => level + value)];
                var low = Filter.LowPass(samples, rate, cutoff * rate, width * rate);
                var high = Filter.HighPass(samples, rate, cutoff * rate, width * rate);

                // the wave is 1 at the start, so that is the share, and it has to be the same everywhere
                var tolerance = 1e-13 + 1e-15 * Math.Abs(level);
                var share = low[0] - level;
                for (var t = 0; t < n; t++)
                {
                    Assert.Equal(level + share * wave[t], low[t], 2 * tolerance);
                    Assert.Equal((1 - share) * wave[t], high[t], 2 * tolerance);
                }

                var isBelow = frequency <= cutoff - width / 2;
                var isAbove = frequency >= cutoff + width / 2;
                Property.Cover(isBelow, 5, "a wave to keep");
                Property.Cover(isAbove, 5, "a wave to remove");
                Property.Cover(!isBelow && !isAbove, 5, "a wave near the cutoff");
                if (isBelow) Assert.Equal(1, share, 0.02 + tolerance);
                else if (isAbove) Assert.Equal(0, share, 0.02 + tolerance);
                else Assert.InRange(share, -0.02 - tolerance, 1.02 + tolerance);

                // a wave at the cutoff itself keeps half
                var widestAtWave = 0.99 * 2 * Math.Min(frequency, 0.5 - frequency);
                if (widestAtWave < narrowest) return;
                var widthAtWave = Math.Min(width, widestAtWave);
                Assert.Equal(0.5, Filter.LowPass(wave, rate, frequency * rate, widthAtWave * rate)[0], 0.02);
            }).CheckOn(300);

    [Fact]
    public void Butterworth_ForEveryOrder_KeepsTheShareInItsFormula() =>
        Property.ForAll(Butterworths(20, 10), Generate.Between(0, 500), HardNumbers.Unit, (drawn, place, rate) =>
        {
            Property.Cover(drawn.Order >= 10, 30, "a high order");
            Property.Cover(drawn.Pass == Pass.Band, 20, "a band");
            var filter = drawn.At(rate);

            // what comes out after a single 1 has every wave in it by the same amount. The share of each is the size
            // of its sum with that wave
            filter.Next(0);
            double[] ringing = [.. Enumerable.Range(0, 30_000).Select(t => filter.Next(t == 0 ? 1 : 0))];

            foreach (var frequency in new[] { place / 1000.0, drawn.Low, drawn.High })
            {
                var (cos, sin) = (0.0, 0.0);
                for (var t = 0; t < ringing.Length; t++)
                {
                    var (s, c) = double.SinCosPi(2 * (frequency * t % 1));
                    (cos, sin) = (cos + c * ringing[t], sin + s * ringing[t]);
                }

                Assert.Equal(drawn.Share(frequency), Math.Sqrt(cos * cos + sin * sin), 1e-11);
            }
        }).CheckOn(30);

    [Fact]
    public void FilterBothWays_ForAWaveThatFitsItsMirror_KeepsTheShareTwiceWithoutADelay() =>
        Property.ForAll(Butterworths(8, 50), Generate.Between(0, 2000), HardNumbers.Offset, (drawn, k, level) =>
        {
            Property.Cover(drawn.Pass == Pass.Band, 20, "a band");
            Property.Cover(Math.Abs(level) >= 1e6, 15, "small beside large");

            // sin(pi * k * t / 2000) is 0 at the first and the last sample, so turned around them it goes on
            double[] wave = [.. Enumerable.Range(0, 2001).Select(t => double.SinPi(k * t % 4000 / 2000.0))];
            double[] samples = [.. wave.Select(value => level + value)];

            var filtered = drawn.At(rate: 1).FilterBothWays(samples);

            var share = drawn.Share(k / 4000.0);
            var kept = drawn.Pass == Pass.Low ? level : 0;
            var tolerance = 1e-9 + 1e-14 * Math.Abs(level);
            for (var t = 0; t < wave.Length; t++)
            {
                Assert.Equal(kept + share * share * wave[t], filtered[t], tolerance);
            }
        }).CheckOn(100);

    /// <summary>The cutoffs are at least narrowest / 1000 away from each other, from 0 and from 1/2.</summary>
    private static Generator<DrawnFilter> Butterworths(int highestOrder, int narrowest) =>
        from pass in Generate.Enum<Pass>()
        from order in Generate.Between(1, highestOrder)
        from low in Generate.Between(narrowest, 500 - 2 * narrowest)
        from high in Generate.Between(low + narrowest, 500 - narrowest)
        select new DrawnFilter(pass, order, low / 1000.0, high / 1000.0);

    /// <summary>A low pass uses only the lower cutoff, and a high pass only the upper one.</summary>
    private sealed record DrawnFilter(Pass Pass, int Order, double Low, double High)
    {
        public Butterworth At(double rate) => Pass switch
        {
            Pass.Low => Butterworth.LowPass(Order, rate, Low * rate),
            Pass.High => Butterworth.HighPass(Order, rate, High * rate),
            _ => Butterworth.BandPass(Order, rate, Low * rate, High * rate),
        };

        /// <summary>1 / root(1 + ratio^(2n)), where time in steps makes tan(pi * f) of a frequency f.</summary>
        public double Share(double frequency)
        {
            var (f, low, high) = (Tangent(frequency), Tangent(Low), Tangent(High));
            var ratio = Pass switch
            {
                Pass.Low => f / low,
                Pass.High => high / f,
                _ => (f * f - low * high) / (f * (high - low)),
            };

            return double.IsInfinity(ratio) || double.IsInfinity(f) && Pass == Pass.Band
                ? 0
                : 1 / Math.Sqrt(1 + Math.Pow(ratio, 2 * Order));
        }

        private static double Tangent(double frequency) =>
            frequency == 0.5 ? double.PositiveInfinity : double.TanPi(frequency);
    }
}
