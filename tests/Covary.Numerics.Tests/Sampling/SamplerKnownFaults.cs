using Covary.Numerics.Sampling;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Sampling;

public class SamplerKnownFaults
{
    // Limits.ToFree divides the distance to the lower limit by the one to the upper limit, 1.8e308 / 0.1 here. That is
    // infinity, so every start is refused
    [Fact]
    public void Metropolis_WhenOnlyTheUpperLimitIsNear_FindsTheMean() =>
        Property.ForAll(Generate.Between(1, 9), Generate.Between(-6, -1), (digit, power) =>
        {
            // e^(x / size) below 0 has a mean of -size
            var size = digit * Math.Pow(10, power);
            var draws = Metropolis.Sample(
                p => p[0] / size, [-size], [size / 5], new Random(1), 5_000, [-double.MaxValue], [0]);

            Assert.Equal(-1, draws.Mean(p => p[0]) / size, 0.2);
        }).CountAtNight(usual: 0.95);

    // the same division, now 1e-20 / 1.8e308. That is 0, so every start is refused again
    [Fact]
    public void Metropolis_WhenOnlyTheLowerLimitIsNear_FindsTheMean() =>
        Property.ForAll(Generate.Between(1, 9), Generate.Between(-25, -16), (digit, power) =>
        {
            // e^(-x / size) above 0 has a mean of size
            var size = digit * Math.Pow(10, power);
            var draws = Metropolis.Sample(
                p => -p[0] / size, [size], [size / 5], new Random(1), 5_000, [0], [double.MaxValue]);

            Assert.Equal(1, draws.Mean(p => p[0]) / size, 0.2);
        }).CountAtNight(usual: 1);
}
