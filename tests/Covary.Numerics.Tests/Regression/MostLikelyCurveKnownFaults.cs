using Covary.Tests;
using QuickCheck;
using static Covary.Numerics.Tests.Regression.MostLikelyCurveRules;

namespace Covary.Numerics.Tests.Regression;

public class MostLikelyCurveKnownFaults
{
    // a count of 0 lies between a few and millions, and has a long exposure. There is a most likely curve, but the
    // search for it runs out of steps
    [Fact]
    public void PoissonFit_WhenAZeroHasALongExposureBesideMillions_IsTheMostLikely() =>
        Property.ForAll(
            Generate.Between(1, 9), Generate.Between(1, 9), Generate.Elements(1000, 10_000),
            (few, millions, exposure) =>
            {
                Point[] points =
                [
                    new(0, -1, 0, 1), new(0, 0, 0, 1), new(2, -1, 0, 1), new(1, 0, few, 1), new(1, 1, 0, exposure),
                    new(1, 2, millions * 1_000_000, 1)
                ];

                AssertIsTheMostLikelyOrRefused(points, (1, 1, 0), isYesOrNo: false);
            }).CountAtNight(usual: 0.35);

    // all counts above 0 are at a = -2, so the mean can fall for ever everywhere else, and no curve is the most likely
    [Fact]
    public void PoissonFit_WhenAGroupIsAllZerosBesideAMillion_Refuses() =>
        Property.ForAll(Generate.Between(1, 9).Array(4, 4), Exposure.Array(10, 10), (few, exposures) =>
        {
            Point[] points =
            [
                new(-2, -2, few[0], 1), new(-2, -1, few[1], 1), new(-2, 0, few[2], 1), new(-2, 1, few[3], 1),
                new(-2, 1, 0, 1), new(-2, -2, 1_000_000, 1), new(2, 0, 0, 1), new(0, 1, 0, 1), new(1, 0, 0, 1),
                new(0, 1, 0, 1)
            ];

            AssertIsTheMostLikelyOrRefused(
                [.. points.Zip(exposures, (point, exposure) => point with { Exposure = exposure })],
                (1, 1, 0),
                isYesOrNo: false);
        }).CountAtNight(usual: 0.0015);

    private static Generator<double> Exposure { get; } = Generate.Elements(1, 0.5, 4, 10);
}
