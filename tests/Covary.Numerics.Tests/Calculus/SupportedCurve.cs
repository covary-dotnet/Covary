using Covary.Numerics.LinearAlgebra;
using Covary.Tests;
using QuickCheck;

namespace Covary.Numerics.Tests.Calculus;

internal enum Spring { Straight, Cubic, Sinh }

internal enum Ends { Values, FirstValueAndLastSlope, LastValueAndFirstSlope }

/// <summary>
/// A rod held at both ends, on springs that pull it back with Stiffness * f(y). The curve is chosen first, as
/// Level + Tilt * t + Wave * sin(Turns * t) for t from 0 to 1, and the load is what bends the rod into it.
/// </summary>
/// <remarks>
/// f never falls, so there is only one curve: between two of them, w'' would have the sign of w, and a w that is 0 at
/// both ends could never turn back.
/// <para>
/// A straight spring can also push, with a Stiffness of -9.8. At -pi^2 = -9.87 the rod would swing by itself, so there
/// a small error in y'' moves y more than 10 times as far.
/// </para>
/// </remarks>
internal sealed record SupportedCurve(
    Spring Spring,
    Ends Ends,
    double Stiffness,
    int Level,
    int Tilt,
    int Wave,
    int Turns,
    double Length,
    double Unit,
    double Factor,
    double Tolerance)
{
    public double[] ValueAt(double t)
    {
        var share = t / Length;
        var (sin, cos) = Math.SinCos(Turns * share);
        var y = Level + Tilt * share + Wave * sin;

        return [Unit * y, Unit / Length * (Tilt + Wave * Turns * cos)];
    }

    public Vector<double> Slope(double t, Vector<double> y)
    {
        var curve = ValueAt(t)[0] / Unit;
        var bend = -Wave * Turns * Turns * Math.Sin(Turns * t / Length);

        return [y[1], Unit / Length / Length * (bend + Stiffness * (Pull(y[0] / Unit) - Pull(curve)))];
    }

    private double Pull(double y) => Spring switch
    {
        Spring.Straight => y,
        Spring.Cubic => y * y * y,
        _ => Math.Sinh(y)
    };

    /// <summary>Factor times what the first condition misses. The same is asked for with any Factor.</summary>
    public Vector<double> Conditions(Vector<double> start, Vector<double> end)
    {
        var (first, last) = (ValueAt(0), ValueAt(Length));
        return Ends switch
        {
            Ends.Values => [Factor * (start[0] - first[0]), end[0] - last[0]],
            Ends.FirstValueAndLastSlope => [Factor * (start[0] - first[0]), end[1] - last[1]],
            _ => [Factor * (start[1] - first[1]), end[0] - last[0]]
        };
    }

    // one tolerance has to do for y and its slope, and is a share of either only where that is above 1. So the tilt is
    // never 0, and a y in a small unit has a slope of the same size
    // units of a million are left out, as SolveBoundaryValues can refuse such a large y from a guess of 0
    public static Generator<SupportedCurve> Draw { get; } =
        from spring in Generate.Enum<Spring>()
        from ends in Generate.Enum<Ends>()
        from stiffness in Generate.Frequency(
            (1, Generate.Constant(spring == Spring.Straight ? -9.8 : 0)), (1, HardNumbers.Positive(-2, 3)))
        from level in Generate.Between(-2, 2)
        from tilt in Generate.Elements(-2, -1, 1, 2)
        from wave in Generate.Between(-2, 2)
        from turns in Generate.Between(1, 6)
        from unit in HardNumbers.Positive(-6, 3)
        from length in unit < 1 ? Generate.Constant(1.0) : HardNumbers.Unit
        from factor in Generate.Frequency((1, Generate.Constant(1.0)), (2, HardNumbers.Positive(-12, 12)))
        from digits in Generate.Between(4, 8)
        select new SupportedCurve(
            spring, ends, stiffness, level, tilt, wave, turns, length, unit, factor, 1 / Math.Pow(10, digits));
}
