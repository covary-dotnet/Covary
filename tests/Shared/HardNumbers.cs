using QuickCheck;

namespace Covary.Tests;

/// <summary>Numbers that show where a method loses digits, or measures against the wrong size.</summary>
internal static class HardNumbers
{
    /// <summary>
    /// From 1e-6 to 1e6. The same problem in millimetres or in kilometres has the same answer, and a tolerance such as
    /// 1e-9 with no unit gives itself away.
    /// </summary>
    public static Generator<double> Unit { get; } = Generate.Between(-6, 6).Select(power => TimesTenTo(1, power));

    /// <summary>
    /// 0, or up to 9e10 times what varies: years counted from 0, or a pressure of 101325 that moves by 1. Sums and
    /// squares of such values nearly cancel.
    /// </summary>
    public static Generator<double> Offset { get; } = Generate.Frequency(
        (1, Generate.Constant(0.0)),
        (2, Generate.Build(Generate.Between(-9, 9), Generate.Between(0, 10), TimesTenTo)));

    /// <summary>Above 0, with one digit, such as 0.003 or 70. The powers of 10 go from lowest to highest.</summary>
    public static Generator<double> Positive(int lowest, int highest) =>
        Generate.Build(Generate.Between(1, 9), Generate.Between(lowest, highest), TimesTenTo);

    // 6 / 10 is 0.6, but 6 * 0.1 is 0.6000000000000001
    private static double TimesTenTo(int digit, int power) =>
        power < 0 ? digit / Math.Pow(10, -power) : digit * Math.Pow(10, power);
}
