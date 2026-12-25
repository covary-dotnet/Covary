using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

internal enum Inside { Root, Log, Sign }

/// <summary>
/// y dies away as Start * exp(-Rate * t), where t goes from 0 to 1, and z' is a root, a log or the sign of y. So z is
/// the area under that.
/// </summary>
internal sealed record DyingValue(Inside Inside, double Rate, double Start, double Length, double Tolerance)
{
    // what the remarks of SolveStiff advise
    private const double LowestInLog = 1e-20;

    public Vector<double> Slope(Vector<double> y) =>
    [
        -Rate / Length * y[0],
        Inside switch
        {
            Inside.Root => Math.Sqrt(Math.Max(0, y[0])),
            Inside.Log => Math.Log(Math.Max(LowestInLog, y[0])),
            _ => Math.Sign(y[0])
        } / Length
    ];

    public double YAt(double t) => Start * Math.Exp(-Rate * t / Length);

    public double AreaAt(double t)
    {
        var share = t / Length;
        if (Inside == Inside.Sign) return Start == 0 ? 0 : share;
        if (Inside == Inside.Root) return 2 * Math.Sqrt(Start) / Rate * (1 - Math.Exp(-Rate * share / 2));

        // the log falls on a straight line, until it stays at its lowest
        var lowest = Math.Log(LowestInLog);
        if (Start <= LowestInLog) return lowest * share;

        var first = Math.Log(Start);
        var falling = Math.Min(share, (first - lowest) / Rate);
        return first * falling - Rate * falling * falling / 2 + lowest * (share - falling);
    }

    public static Generator<DyingValue> Draw { get; } =
        from inside in Generate.Enum<Inside>()
        from rate in HardNumbers.Positive(-1, 9)
        from start in Generate.Frequency((1, Generate.Constant(0.0)), (4, HardNumbers.Positive(-3, 12)))
        from length in HardNumbers.Unit
        from digits in Generate.Between(5, 13)
        select new DyingValue(inside, rate, start, length, 1 / Math.Pow(10, digits));
}
