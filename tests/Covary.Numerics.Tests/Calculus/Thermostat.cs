using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>
/// A room settles towards Target, until it has gone this Share of the way there. With ByTime the caller works out when
/// that is, and ends the range there. Without, until has to find it.
/// </summary>
internal sealed record Leg(int Target, double Share, bool ByTime);

/// <summary>A room that starts at 0, and whose Target jumps after each leg.</summary>
internal sealed record Thermostat(Leg[] Legs, double Rate, double Unit, double Tolerance)
{
    public static Generator<Thermostat> Draw(int slowest, int fastest)
    {
        var leg = Generate.Build(
            Generate.Between(1, 9), Generate.Between(1, 9), Generate.Boolean(),
            (target, tenths, byTime) => new Leg(target, tenths / 10.0, byTime));

        // heat and cool in turn, each further than before, so that no leg begins near its target
        return
            from legs in leg.Array(1, 4)
            from rate in HardNumbers.Positive(slowest, fastest)
            from unit in HardNumbers.Unit
            from digits in Generate.Between(5, 11)
            select new Thermostat(
                [.. legs.Select((leg, i) => leg with { Target = (i % 2 == 0 ? 1 : -1) * (10 * (i + 1) + leg.Target) })],
                rate,
                unit,
                1 / Math.Pow(10, digits));
    }
}
