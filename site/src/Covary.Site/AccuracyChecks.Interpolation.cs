using Covary.Numerics.Interpolation;

namespace Covary.Site;

public sealed partial class AccuracyChecks
{
    private const string Fractions = "FLINT 3.6.0, in exact fractions";

    private IEnumerable<AccuracyCheck> CheckInterpolation()
    {
        const string Area = "Interpolation";
        const string Url = "https://flintlib.org";

        yield return new(
            Area,
            "Cubic splines, and monotone ones",
            ManyDigits,
            Fractions,
            Url,
            Use<IReadOnlyList<AccuracyCase>>("interpolation/splines.txt", lines =>
            {
                var curves = ReadBlocks(lines);
                Expect(32, curves.Count, "splines");

                // 8 sets of points for each kind
                return
                [
                    .. curves[..8].Select(one => CheckCurve(one, (x, y) => CubicSpline.Through(x, y).At)),
                    .. curves[8..16].Select(one => CheckCurve(one, (x, y) => CubicSpline.Natural(x, y).At)),
                    .. curves[16..24].Select(one => CheckCurve(one, (x, y) =>
                    {
                        var slopes = ReadNumbers(one["slopes at the ends"]);
                        return CubicSpline.Clamped(x, y, slopes[0], slopes[1]).At;
                    })),
                    .. curves[24..].Select(one => CheckCurve(one, (x, y) => MonotoneSpline.Through(x, y).At)),
                ];
            }))
        {
            Note = "8 sets of 6 to 60 points, with even and uneven gaps, and 4 curves through each: the not-a-knot, " +
                   "natural and clamped splines, and the monotone one, PCHIP. The largest error at 40 places in " +
                   "between counts, as a share of the largest height there. In the hardest set, some gaps are " +
                   "1,000 times as wide as others.",
        };
        yield return new(
            Area,
            "One polynomial through all points",
            ManyDigits,
            Fractions,
            Url,
            Use("interpolation/polynomials.txt", lines =>
            {
                var curves = ReadBlocks(lines);
                Expect(17, curves.Count, "polynomials");

                return curves.Select(one =>
                    CheckCurve(one, (x, y) => PolynomialInterpolation.Through(x, y).At)).ToList();
            }))
        {
            Note = "4 to 40 points, evenly spaced, uneven, or close together at the ends as Chebyshev has them. The " +
                   "largest error at 20 places in between counts, as a share of the largest height there. With 30 " +
                   "even points the curve swings far up and down near the ends, and that costs digits.",
        };
    }

    private static AccuracyCase CheckCurve(
        Dictionary<string, string[]> problem, Func<double[], double[], Func<double, double>> covary)
    {
        var name = string.Join(" ", problem["about"]);
        var ours = Ask(name, () =>
            [.. ReadNumbers(problem["at"]).Select(covary(ReadNumbers(problem["x"]), ReadNumbers(problem["y"])))]);

        return new AccuracyCase(name, AgreeingDigits.CountTogether(ours, ExpectWholeOrZero(problem["answer"])));
    }
}
