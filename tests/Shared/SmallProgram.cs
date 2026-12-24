using QuickCheck;

namespace Covary.Tests;

/// <summary>The sum of Factors[i] * x[i] is AtMost, AtLeast or Exactly Value.</summary>
internal sealed record Limit(string Kind, double[] Factors, double Value);

/// <summary>
/// The lowest value of x . Hessian . x / 2 + Costs . x, for two or three inputs from 0 to 5 that keep every limit.
/// </summary>
/// <remarks>
/// The numbers are small whole ones, so that many limits meet in one point, many points are as low, and about a third
/// of the programs have no answer. Some limits have a factor that is small beside the others, or are nearly parallel to
/// the one before, and some inputs hardly bend the value. Every number is a whole one times a power of 2, so a double
/// holds it exactly.
/// </remarks>
internal sealed record SmallProgram(double[][] Hessian, double[] Costs, Limit[] Limits)
{
    // 2^-20 is about 1e-6
    private const int SmallestFactor = 20;

    public const double Most = 5;

    /// <summary>A program with straight lines only, where the Hessian is 0.</summary>
    public static Generator<SmallProgram> Linear { get; } = Draw(mostCurves: 0, closestToParallel: 10);

    /// <summary>The Hessian is the sum of up to three squares (g . x)^2, so the value bends down nowhere.</summary>
    public static Generator<SmallProgram> Quadratic { get; } = Draw(mostCurves: 3, closestToParallel: 10);

    /// <summary>
    /// The same, with limits that differ by as little as 2^-40. LinearProgram and QuadraticProgram can still refuse those,
    /// or miss the lowest value a little, so they are a known fault and not in the rule.
    /// </summary>
    public static Generator<SmallProgram> NearlyParallel { get; } = Draw(mostCurves: 3, closestToParallel: 40);

    /// <summary>Limits that are nearly parallel differ by as little as 2^-closestToParallel.</summary>
    private static Generator<SmallProgram> Draw(int mostCurves, int closestToParallel)
    {
        var row = Generate.Between(-3, 3).Array(3, 3).Select(whole => whole.Select(x => (double)x).ToArray());
        var curve = Generate.Build(row, OftenOr(1, SmallestFactor), (g, small) => new[] { small * g[0], g[1], g[2] });
        var limit = Generate.Build(
            Generate.Elements("AtMost", "AtLeast", "Exactly"),
            row,
            OftenOr(1, SmallestFactor),
            Generate.Between(-6, 12),
            (kind, factors, small, value) => new Limit(kind, [small * factors[0], .. factors[1..]], value));

        return Generate.Build(
            Generate.Between(2, 3),
            row,
            curve.Array(0, mostCurves),
            Generate.Tuple(limit, OftenOr(0, closestToParallel)).Array(0, 4),
            (inputs, costs, curves, drawn) =>
            {
                var limits = new List<Limit>();
                foreach (var (next, distance) in drawn)
                {
                    limits.Add(distance == 0 || limits.Count == 0 ? next : AlmostParallel(limits[^1], next, distance));
                }

                double[][] hessian = [.. Enumerable.Range(0, inputs).Select(i =>
                    Enumerable.Range(0, inputs).Select(j => curves.Sum(g => g[i] * g[j])).ToArray())];

                return new SmallProgram(
                    hessian, costs[..inputs], [.. limits.Select(x => x with { Factors = x.Factors[..inputs] })]);
            });
    }

    private static Limit AlmostParallel(Limit before, Limit next, double distance) => new(
        next.Kind,
        [.. before.Factors.Zip(next.Factors, (factor, change) => factor + distance * change)],
        before.Value + distance * next.Value);

    /// <summary>Three times in four the given number, and else 1/2, 1/4 and so on, down to 2^-halvings.</summary>
    private static Generator<double> OftenOr(double usual, int halvings) => Generate.Frequency(
        (3, Generate.Constant(usual)), (1, Generate.Between(1, halvings).Select(halving => Math.ScaleB(1, -halving))));
}
