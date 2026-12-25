using Covary.Numerics.Signals;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Signals;

public class CrossCorrelationRules
{
    /// <summary>The changes of a list that begins and ends at 0. They add up to 0, so their mean is 0.</summary>
    private static Generator<int[]> Pulse { get; } = Generate.Between(-9, 9).Array(1, 60)
        .Where(heights => heights.Any(height => height != 0))
        .Select(heights => heights.Append(0).Zip(heights.Prepend(0), (after, before) => after - before).ToArray());

    [Fact]
    public void Between_WhenTheReferenceIsInTheSignal_FindsWhereItBegins() =>
        Property.ForAll(
            Pulse,
            Generate.Tuple(Generate.Between(0, 200), Generate.Between(0, 50)),
            Generate.Tuple(HardNumbers.Offset, HardNumbers.Unit),
            (pulse, zeros, sizes) =>
            {
                var ((before, after), (level, unit)) = (zeros, sizes);
                Property.Cover(pulse.Length <= 3, 2, "a short pulse");
                Property.Cover(Math.Abs(level) >= 1e6, 15, "small beside large");
                int[] placed = [.. new int[before], .. pulse, .. new int[after]];
                double[] signal = [.. placed.Select(height => unit * (level + height))];
                double[] reference = [.. pulse.Select(height => (double)height)];

                var forwards = CrossCorrelation.Between(signal, reference);
                var backwards = CrossCorrelation.Between(reference, signal);

                // by Cauchy-Schwarz no other place is as good, unless the pulse is all 0. The sums are whole numbers,
                // so the next best is at least 1 lower. Rounding moves them by at most 0.02, at a level of 9e10
                Assert.Equal(before, forwards.Delay);
                Assert.Equal(-before, backwards.Delay);

                // a level of 1e10 leaves about 6 digits of a pulse of 1
                var tolerance = 1e-14 + 1e-15 * Math.Abs(level);
                var squares = pulse.Sum(height => height * height);
                Assert.Equal(Enumerable.Range(1 - pulse.Length, placed.Length + pulse.Length - 1), forwards.Lags);
                for (var i = 0; i < forwards.Lags.Length; i++)
                {
                    var lag = forwards.Lags[i];
                    var sum = 0;
                    for (var t = Math.Max(0, -lag); t < pulse.Length && t + lag < placed.Length; t++)
                    {
                        sum += placed[t + lag] * pulse[t];
                    }

                    Assert.Equal((double)sum / squares, forwards.Values[i], tolerance);
                    Assert.Equal((double)sum / squares, backwards.Values[^(i + 1)], tolerance);
                }
            }).CheckOn(200);
}
