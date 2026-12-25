using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Optimization;

public class ProgramKnownFaults
{
    [Fact]
    public void QuadraticProgram_WhenLimitsAreNearlyParallel_FindsTheLowestPoint() =>
        Property.ForAll(SmallProgram.NearlyParallel, ProgramRules.AssertFindsTheLowestPoint).CountAtNight(usual: 0.004);
}
