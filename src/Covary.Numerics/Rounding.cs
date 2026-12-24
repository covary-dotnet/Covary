using System.Numerics;

namespace Covary.Numerics;

internal static class Rounding
{
    /// <summary>
    /// The gap between 1 and the next number, about 2e-16 for a double and 1e-7 for a float. A result has a relative
    /// error of at most half of this.
    /// </summary>
    public static T MachineEpsilon<T>() where T : IFloatingPointIeee754<T> => T.BitIncrement(T.One) - T.One;

    /// <summary>MachineEpsilon for a type that may be Complex, which holds two doubles.</summary>
    public static double MachineEpsilonAsDouble<T>() where T : INumberBase<T> => T.One switch
    {
        float => MachineEpsilon<float>(),
        Half => (double)MachineEpsilon<Half>(),
        _ => MachineEpsilon<double>()
    };

    /// <summary>The distance from x to the next double, further from 0.</summary>
    public static double GapAt(double x) => Math.BitIncrement(Math.Abs(x)) - Math.Abs(x);

    /// <summary>
    /// 16 gaps between doubles at x. In a shorter step, points that should be apart may round to the same double.
    /// </summary>
    public static double ShortestStep(double x) => 16 * GapAt(x);

    /// <summary>
    /// Whether a standard deviation is so small that rounding values of this size could have caused it.
    /// </summary>
    public static bool IsOnlyRounding(double deviation, double size)
    {
        // values such as 0.1 + 0.2 and 0.3 should be equal, and differ only by rounding
        // doubles of this size are 1e-16 to 2e-16 of it apart, so a spread under 1e-15 of it is only a few steps
        return deviation <= 1e-15 * Math.Abs(size);
    }
}
