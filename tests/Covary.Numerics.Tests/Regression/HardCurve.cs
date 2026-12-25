using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Regression;

/// <summary>
/// Points around Height * shape(x) + Constant, where Inner has the parameters of the shape, such as the rate of a
/// decay. These are plain numbers, and X, Y, Truth and Start are what a fit sees, in the units.
/// </summary>
/// <remarks>
/// x is 0, 1, 2 and so on, up to 19. The constant is one more parameter to find, or a known part of the curve, and can
/// be 9e10. Every guess is within 20% of the parameter, and that of the constant within 20% of the height.
/// </remarks>
internal sealed record HardCurve(
    string Shape, int Height, double[] Inner, double Constant, bool IsConstantKnown, double UnitX, double UnitY,
    int[] GuessPercent, (int NoisePercent, double Error)[] Points)
{
    /// <summary>The power of the unit of x in the height and in each inner parameter: a rate is 1 / x.</summary>
    private sealed record Kind(
        string Shape, Generator<double[]> Inner, int[] PowersOfX, Func<Dual, Vector<Dual>, Dual> At);

    private static readonly Kind[] Kinds =
    [
        new("decay", Tenths((1, 15)), [0, -1], (x, p) => Dual.Exp(-p[0] * x)),
        new("saturation", Tenths((5, 50)), [0, 1], (x, p) => x / (p[0] + x)),

        // a rate that is 20% off moves the last point by about a sixth of a wave. At a rate of 0.5 it is nearly a
        // third, and then another wave can be the closest one around
        new("wave", Tenths((3, 3), (1, 30)), [0, -1, 0], (x, p) => Dual.Sin(p[0] * x + p[1])),

        // the peak is at most 1 from its guess, which is less than its width
        new("bell", Tenths((20, 50), (1, 7)), [0, 1, -2], (x, p) => Dual.Exp(-p[1] * (x - p[0]) * (x - p[0]))),
        new("S", Tenths((5, 30), (20, 70)), [0, -1, 1], (x, p) => 1 / (1 + Dual.Exp(-p[0] * (x - p[1])))),

        // these have their corner exactly on a point. From any start, two points or more are on the slope
        new("line after a corner", Corner, [-1, 1], (x, p) => Dual.Max(x - p[0], 0)),
        new("line up to a corner", Corner, [-1, 1], (x, p) => Dual.Max(p[0] - x, 0))
    ];

    private Kind OfShape => Kinds.Single(kind => kind.Shape == Shape);

    public static Generator<HardCurve> Draw(params int[] mostNoise) =>
        from kind in Generate.Elements(Kinds)
        from height in Generate.Elements(1, 2, 5, -1, -3)
        from inner in kind.Inner
        from constant in HardNumbers.Offset
        from isKnown in Generate.Boolean()
        from unitX in HardNumbers.Unit
        from unitY in HardNumbers.Unit
        from guess in Generate.Between(-20, 20).Array(4, 4)
        from noise in Generate.Elements(mostNoise)
        from count in Generate.Between(10, 60)
        from points in Generate.Tuple(Generate.Between(-noise, noise), Generate.Elements(1, 0.5, 2, 5))
            .Array(count, count)
        select new HardCurve(
            kind.Shape, height, inner, constant, isKnown || constant == 0, unitX, unitY, guess, points);

    /// <summary>x without its unit. After 20 points, the next are measured at the same places again.</summary>
    public double[] Places() => [.. Points.Select((_, i) => (double)(i % 20))];
    public double[] X() => [.. Places().Select(x => x * UnitX)];
    public double[] Errors() => [.. Points.Select(point => point.Error)];

    public double[] Y()
    {
        var truth = Truth();

        return [.. X().Zip(Points, (x, point) => point.NoisePercent / 100.0 * Height * UnitY +
            At(x, Vector<Dual>.Create(truth.Length, j => truth[j])).Value)];
    }

    /// <summary>The unit of each parameter: the height, the inner ones, and the constant if it is not known.</summary>
    public double[] Units()
    {
        double[] units = [.. OfShape.PowersOfX.Select(power => Math.Pow(UnitX, power)), UnitY];
        units[0] *= UnitY;

        return IsConstantKnown ? units[..^1] : units;
    }

    public double[] Truth()
    {
        double[] plain = [Height, .. Inner, Constant];

        return [.. plain.Zip(Units(), (value, unit) => value * unit)];
    }

    public double[] Start() => [.. Truth().Select((value, j) =>
        value + GuessPercent[j] / 100.0 * (j > Inner.Length ? Height * UnitY : value))];

    public Dual At(double x, Vector<Dual> p) =>
        p[0] * OfShape.At(x, p[1..(Inner.Length + 1)]) + (IsConstantKnown ? Constant * UnitY : p[^1]);

    private static Generator<double[]> Corner => Generate.Between(2, 6).Select(at => new double[] { at });

    private static Generator<double[]> Tenths(params (int, int)[] ranges) =>
        Generate.Sequence(ranges.Select(range => Generate.Between(range.Item1, range.Item2)))
            .Select(tenths => tenths.Select(value => value / 10.0).ToArray());
}
