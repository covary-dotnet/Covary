using Covary.GaussianProcesses.Kernels;
using Covary.Tests;
using QuickCheck;

namespace Covary.GaussianProcesses.Tests;

/// <summary>
/// Up to 8 readings of a curve, and the model of it. They are in any order, and often two or more are at the same x.
/// </summary>
/// <remarks>
/// At, Y and LengthScale are for a curve with a variance of 1. UnitX, UnitY and Start then move it, as a different
/// unit or a date would. Start can be 9e10 times what x varies. Noise and Errors are shares of the variance and of the
/// deviation of the curve.
/// </remarks>
internal sealed record HardReadings(
    string Kernel, double LengthScale, double Noise, Reading[] Readings, double UnitX, double UnitY, double Start)
{
    // less noise than 1e-6 loses digits to the rounding of the covariances, before Fit has done anything
    public static Generator<HardReadings> Draw(double leastNoise = 1e-6) =>
        from kernel in Generate.Elements(
            "Matern12", "Matern32", "Matern52", "Rbf", "RationalQuadratic", "Periodic", "Linear", "Matern52 + Linear",
            "Rbf * Periodic")
        from lengthScale in Generate.Elements(0.1, 1, 3, 30)
        from noise in Generate.Elements(1, 0.1, 1e-3, 1e-6)
        from readings in Generate.Build(
                Generate.Between(-10, 10), Generate.Between(-9, 9), Generate.Between(0, 9),
                (at, y, error) => new Reading(at / 4.0, y / 3.0, error / 10.0))
            .Array(1, 8)
        from unitX in HardNumbers.Unit
        from unitY in HardNumbers.Unit
        from start in HardNumbers.Offset
        select new HardReadings(
            kernel, lengthScale, Math.Max(noise, leastNoise), readings, unitX, unitY, start * unitX);

    public double[] X => [.. Readings.Select(reading => XAt(reading.At))];
    public double[] Y => [.. Readings.Select(reading => reading.Y * UnitY)];

    /// <summary>An error of 0 is not allowed, so these start at the deviation of the noise.</summary>
    public double[] StandardErrors =>
        [.. Readings.Select(reading => (reading.Error + Math.Sqrt(Noise)) * UnitY)];

    public double XAt(double at) => Start + at * UnitX;

    public GaussianProcess Model()
    {
        var (scale, variance) = (LengthScale * UnitX, UnitY * UnitY);
        var linear = new Linear(variance / (UnitX * UnitX), variance, center: Start);
        var periodic = new Periodic(lengthScale: 1, period: 3 * UnitX, variance);
        Kernel kernel = Kernel switch
        {
            "Matern12" => new Matern12(scale, variance),
            "Matern32" => new Matern32(scale, variance),
            "Matern52" => new Matern52(scale, variance),
            "Rbf" => new Rbf(scale, variance),
            "RationalQuadratic" => new RationalQuadratic(scale, alpha: 0.5, variance),
            "Periodic" => periodic,
            "Linear" => linear,
            "Matern52 + Linear" => new Matern52(scale, variance) + linear,
            "Rbf * Periodic" => new Rbf(scale, 1) * periodic,
            _ => throw new ArgumentOutOfRangeException(nameof(Kernel), Kernel, "There is no such kernel here")
        };

        return new GaussianProcess(kernel, Noise * variance);
    }

    public override string ToString() =>
        $"{Kernel}, length scale {LengthScale}, noise {Noise}, units {UnitX} and {UnitY}, start {Start}, at " +
        string.Join(" ", Readings.Select(reading => $"({reading.At}, {reading.Y}, {reading.Error})"));
}

/// <summary>One reading. Error is its own standard error, for a fit that takes them.</summary>
internal sealed record Reading(double At, double Y, double Error);
