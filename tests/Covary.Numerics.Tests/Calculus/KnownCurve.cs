using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

internal enum Bend { Logistic, Tangent, Square, Diode, Gompertz, SquareRootTank, CubeRootTank, FifthRootTank }

/// <summary>
/// y' = Rate * f(y), whose solution has a closed form. y is measured in Unit and t in Length, so the curve is the same
/// one in micrometres and hours, and a large Rate makes it stiff.
/// </summary>
internal sealed record KnownCurve(
    Bend Bend, double Rate, double Start, bool WrittenOut, double Length, double Unit, double Tolerance)
{
    public double Slope(double y) => Unit * Rate / Length * PlainSlope(y / Unit);

    public double ValueAt(double t) => Unit * PlainValue(Rate * t / Length);

    // each slope in two forms, that round differently
    private double PlainSlope(double y) => (Bend, WrittenOut) switch
    {
        (Bend.Logistic, false) => y * (1 - y),
        (Bend.Logistic, true) => y - y * y,
        (Bend.Tangent, false) => (1 - y) * (1 + y),
        (Bend.Tangent, true) => 1 - y * y,
        (Bend.Square, false) => -y * (2 + y),
        (Bend.Square, true) => 1 - (1 + y) * (1 + y),
        (Bend.Diode, false) => -double.ExpM1(y),
        (Bend.Diode, true) => 1 - Math.Exp(y),
        (Bend.Gompertz, _) when y == 0 => 0,
        (Bend.Gompertz, false) => -y * Math.Log(y),
        (Bend.Gompertz, true) => y * (Math.Log(7) - Math.Log(7 * y)),
        (_, false) => 1 - double.RootN(Math.Max(0, y), Root),
        (_, true) => 1 - Math.Pow(Math.Max(0, y), 1.0 / Root)
    };

    internal bool IsTank => Bend is Bend.SquareRootTank or Bend.CubeRootTank or Bend.FifthRootTank;

    private int Root => Bend switch { Bend.SquareRootTank => 2, Bend.CubeRootTank => 3, _ => 5 };

    private double PlainValue(double time)
    {
        var left = Math.Exp(-time);
        switch (Bend)
        {
            case Bend.Logistic: return Start == 0 ? 0 : 1 / (1 + (1 / Start - 1) * left);
            case Bend.Tangent: return (Start + Math.Tanh(time)) / (1 + Start * Math.Tanh(time));
            case Bend.Square:
                var share = Start / (2 + Start) * left * left;
                return 2 * share / (1 - share);
            case Bend.Diode: return -double.LogP1(double.ExpM1(-Start) * left);
            case Bend.Gompertz: return Start == 0 ? 0 : Math.Pow(Start, left);
            default: return TankAt(time);
        }
    }

    // a tank that fills at a steady rate and leaks as a root of its height settles at 1. With y = s^n the time is the
    // integral of n * s^(n - 1) / (1 - s), so look for the s that takes this long, by halving
    private double TankAt(double time)
    {
        var start = double.RootN(Start, Root);
        if (start == 1) return 1;
        var (first, last) = (start, 1.0);
        for (var i = 0; i < 100; i++)
        {
            var middle = (first + last) / 2;
            if (TimeTo(middle) - TimeTo(start) < time) first = middle;
            else last = middle;
        }

        return Math.Pow(first, Root);
    }

    private double TimeTo(double s)
    {
        // 1 / (1 - s) is 1 + s + s^2 + ..., which gives n * (s^n / n + s^(n + 1) / (n + 1) + ...)
        if (s is >= 0 and < 0.5) return Root * Enumerable.Range(Root, 60).Sum(j => Math.Pow(s, j) / j);

        // all the terms add up to -log(1 - s), so leave out those before s^n
        return Root * (-Math.Log(Math.Abs(1 - s)) - Enumerable.Range(1, Root - 1).Sum(j => Math.Pow(s, j) / j));
    }

    /// <summary>Where y settles at 0, Unit is 1 at most, as a larger one needs more digits than a double has.</summary>
    public static Generator<KnownCurve> Draw(int slowest, int fastest) =>
        from bend in Generate.Enum<Bend>()
        from rate in HardNumbers.Positive(slowest, fastest)
        from start in Generate.Frequency((1, Generate.Constant(0.0)), (2, HardNumbers.Positive(-1, 0)))
        from writtenOut in Generate.Boolean()
        from length in HardNumbers.Unit
        from backwards in Generate.Boolean()
        from unit in Generate.Between(-6, bend is Bend.Square or Bend.Diode ? 0 : 12)
        from digits in Generate.Between(5, 11)
        select new KnownCurve(
            bend,
            rate,
            start,
            writtenOut,
            backwards ? -length : length,
            unit < 0 ? 1 / Math.Pow(10, -unit) : Math.Pow(10, unit),
            1 / Math.Pow(10, digits));
}
